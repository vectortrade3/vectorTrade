"""
VectorTrade Offline - TradingView Pine Script (v4/v5/v6) Parser, Validator & VM Engine

Supports arbitrary TradingView Pine Script strategies and signal indicators:
1. Lexical & structural completeness validator (catches truncated pastes, unbalanced
   parens/brackets, unclosed strings/comments, incomplete blocks, missing signals,
   and dry-run runtime errors with line numbers before running multi-year backtests).
2. Full indentation-aware AST parser & interpreter supporting:
   - `strategy(...)` / `indicator(...)` / `study(...)` metadata extraction
   - `input.int`, `input.float`, `input.bool`, `input.string`, `input.time`, `input.source`
   - `var`, `varip`, explicit types, tuple destructuring `[a, b, c] = ...`, `:=`, `+=`, etc.
   - `if / else if / else` statements & expressions, `for`, `switch`, user-defined `=>` functions
   - History referencing `series[n]`, ternaries `c ? a : b`, Pine `na`/`nz`/`iff` semantics
   - Full `ta.*` & v4 indicator suite (SMA, EMA, RMA, WMA, VWMA, HMA, ATR, TR, DMI/ADX,
     RSI, MACD, Bollinger Bands, Supertrend, Stoch, CCI, MFI, OBV, SAR, Crossover/Crossunder,
     Highest/Lowest, Stdev, Change, ROC, Mom, BarsSince, ValueWhen, Rising/Falling, Cum)
3. Unified signal detection across:
   - `strategy.entry`, `strategy.order`, `strategy.close`, `strategy.close_all`, `strategy.exit`
   - Visual markers/labels: `plotshape`, `plotchar`, `label.new`, `alertcondition`
   - Standard buy/sell boolean variables when no strategy/label calls exist
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union


# ---------------------------------------------------------------------------
# Exceptions & Pine NA helpers
# ---------------------------------------------------------------------------

class PineValidationError(Exception):
    """Raised when pasted Pine Script is incomplete, invalid, or lacks trade signals."""

    def __init__(self, message: str, line: Optional[int] = None, snippet: str = ""):
        self.line = line
        self.snippet = snippet
        super().__init__(message)


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


class _NaSentinel:
    def __repr__(self) -> str:
        return "na"

    def __bool__(self) -> bool:
        return False


NA = _NaSentinel()


def is_na(v: Any) -> bool:
    if v is None or v is NA:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return False


def pine_bool(v: Any) -> bool:
    if v is None or v is NA or v is False:
        return False
    if isinstance(v, float):
        return (not math.isnan(v)) and (v != 0.0)
    if isinstance(v, int):
        return v != 0
    if isinstance(v, str):
        return len(v) > 0
    return bool(v)


def pine_float(v: Any) -> Optional[float]:
    if is_na(v):
        return None
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        f = float(v)
        return None if math.isnan(f) else f
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except Exception:
        return None


def pine_num(v: Any, default: float = 0.0) -> float:
    f = pine_float(v)
    return default if f is None else f


def _parse_timestamp_arg(val: Any) -> float:
    """Converts Pine timestamp string/datetime components to epoch milliseconds."""
    if isinstance(val, (int, float)) and not is_na(val):
        return float(val)
    s = str(val or "").strip().strip('"').strip("'")
    if not s:
        return 0.0
    s_clean = re.sub(r"(GMT|UTC)[+-]\d+(?::?\d+)?$", "", s).strip()
    for fmt in (
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%d %b %Y %H:%M:%S",
        "%d %b %Y",
        "%Y/%m/%d",
    ):
        try:
            dt = datetime.strptime(s_clean, fmt).replace(tzinfo=timezone.utc)
            return dt.timestamp() * 1000.0
        except Exception:
            continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp() * 1000.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Lexer & Structural Completeness Checker
# ---------------------------------------------------------------------------

@dataclass
class Token:
    kind: str
    value: Any
    line: int
    col: int


_KEYWORDS = {
    "var", "varip", "if", "else", "for", "to", "by", "while", "switch",
    "and", "or", "not", "true", "false", "na", "break", "continue",
    "export", "import", "as", "type", "method", "return", "in",
}

_TYPE_KEYWORDS = {
    "int", "float", "bool", "string", "color", "label", "line", "box", "table",
    "array", "matrix", "map", "series", "simple", "const",
}

_TRAILING_CONTINUATION_VALUES = {
    "=", ":=", "+=", "-=", "*=", "/=", "%=",
    "+", "-", "*", "/", "%", "==", "!=", "<", "<=", ">", ">=",
    "and", "or", "not", "?", ":", ",",
}

_TWO_CHAR_OPS = {"==", "!=", "<=", ">=", ":=", "+=", "-=", "*=", "/=", "%=", "=>"}
_SINGLE_CHAR_OPS = set("+-*/%<>=?:.,()[]{}")


def preprocess_and_tokenize(source: str) -> Tuple[List[Token], Dict[str, Any]]:
    """
    Performs lexical + structural validation and tokenizes Pine Script into
    indentation-aware tokens (`INDENT`, `DEDENT`, `NEWLINE`, `IDENT`, etc.).
    """
    if not source or not source.strip():
        raise PineValidationError("Script editor is empty. Paste a TradingView Pine Script strategy or indicator first.", line=1)

    normalized = source.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = normalized.split("\n")

    version_match = re.search(r"//\s*@version\s*=\s*(\d+)", normalized)
    meta: Dict[str, Any] = {
        "pine_version": int(version_match.group(1)) if version_match else None,
        "line_count": len(raw_lines),
        "raw_lines": raw_lines,
    }

    # First pass: strip /* */ comments while preserving exact line count and catching unclosed /* or strings
    cleaned_chars: List[str] = []
    i = 0
    n = len(normalized)
    cur_line = 1
    in_block_comment = False
    block_comment_start_line = 1
    in_line_comment = False
    in_str: Optional[str] = None
    str_start_line = 1
    bracket_stack: List[Tuple[str, int]] = []
    match_open = {")": "(", "]": "[", "}": "{"}

    while i < n:
        ch = normalized[i]
        nxt = normalized[i + 1] if i + 1 < n else ""

        if ch == "\n":
            if in_str is not None:
                raise PineValidationError(
                    f"Incomplete string literal started on line {str_start_line} (missing closing {in_str}).",
                    line=str_start_line,
                    snippet=raw_lines[str_start_line - 1].strip() if str_start_line <= len(raw_lines) else "",
                )
            in_line_comment = False
            cleaned_chars.append("\n")
            cur_line += 1
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                cleaned_chars.append("  ")
                i += 2
            else:
                cleaned_chars.append(" ")
                i += 1
            continue

        if in_line_comment:
            i += 1
            continue

        if in_str is not None:
            cleaned_chars.append(ch)
            if ch == "\\" and i + 1 < n:
                cleaned_chars.append(normalized[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            block_comment_start_line = cur_line
            cleaned_chars.append("  ")
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            str_start_line = cur_line
            cleaned_chars.append(ch)
            i += 1
            continue

        if ch in ("(", "[", "{"):
            bracket_stack.append((ch, cur_line))
        elif ch in (")", "]", "}"):
            if not bracket_stack:
                raise PineValidationError(
                    f"Unexpected closing '{ch}' on line {cur_line} with no matching '{match_open[ch]}'.",
                    line=cur_line,
                    snippet=raw_lines[cur_line - 1].strip() if cur_line <= len(raw_lines) else "",
                )
            top_ch, top_line = bracket_stack.pop()
            if top_ch != match_open[ch]:
                raise PineValidationError(
                    f"Mismatched bracket on line {cur_line}: expected closing for '{top_ch}' (line {top_line}), got '{ch}'.",
                    line=cur_line,
                    snippet=raw_lines[cur_line - 1].strip() if cur_line <= len(raw_lines) else "",
                )

        cleaned_chars.append(ch)
        i += 1

    if in_str is not None:
        raise PineValidationError(
            f"Incomplete string literal on line {str_start_line} (missing closing {in_str}).",
            line=str_start_line,
            snippet=raw_lines[str_start_line - 1].strip() if str_start_line <= len(raw_lines) else "",
        )
    if in_block_comment:
        raise PineValidationError(
            f"Unclosed block comment /* started on line {block_comment_start_line}.",
            line=block_comment_start_line,
        )
    if bracket_stack:
        open_ch, open_line = bracket_stack[-1]
        raise PineValidationError(
            f"Incomplete script: unclosed '{open_ch}' opened on line {open_line}.",
            line=open_line,
            snippet=raw_lines[open_line - 1].strip() if open_line <= len(raw_lines) else "",
        )

    cleaned_src = "".join(cleaned_chars)
    lines = cleaned_src.split("\n")

    # Quick check for completely non-empty code lines
    meaningful_lines = [ln for ln in lines if ln.strip()]
    if len(meaningful_lines) < 2:
        raise PineValidationError(
            "Script is incomplete (too few statements). Paste the full TradingView Pine Script source code.",
            line=len(lines),
        )

    # Tokenize line-by-line tracking paren depth & Pine indentation rules
    tokens: List[Token] = []
    indent_stack: List[int] = [0]
    paren_depth = 0
    prev_line_ended_cont = False
    prev_line_was_block_header = False

    def _scan_line_tokens(line_str: str, line_no: int) -> List[Token]:
        out: List[Token] = []
        idx = 0
        ln = len(line_str)
        while idx < ln:
            c = line_str[idx]
            if c in (" ", "\t"):
                idx += 1
                continue
            if c == "#" and re.match(r"#[0-9A-Fa-f]{6,8}\b", line_str[idx:]):
                m_hex = re.match(r"#[0-9A-Fa-f]{6,8}", line_str[idx:])
                hex_tok = m_hex.group(0)
                out.append(Token("STRING", hex_tok, line_no, idx + 1))
                idx += len(hex_tok)
                continue
            if c in ('"', "'"):
                q = c
                j = idx + 1
                buf = []
                while j < ln:
                    cj = line_str[j]
                    if cj == "\\" and j + 1 < ln:
                        esc = line_str[j + 1]
                        buf.append({ "n": "\n", "t": "\t", "r": "\r" }.get(esc, esc))
                        j += 2
                        continue
                    if cj == q:
                        break
                    buf.append(cj)
                    j += 1
                out.append(Token("STRING", "".join(buf), line_no, idx + 1))
                idx = j + 1
                continue
            if c.isdigit() or (c == "." and idx + 1 < ln and line_str[idx + 1].isdigit()):
                m = re.match(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", line_str[idx:])
                num_txt = m.group(0)
                val: Any = float(num_txt) if ("." in num_txt or "e" in num_txt.lower()) else int(num_txt)
                out.append(Token("NUMBER", val, line_no, idx + 1))
                idx += len(num_txt)
                continue
            if c.isalpha() or c == "_":
                m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", line_str[idx:])
                word = m.group(0)
                if word in _KEYWORDS:
                    out.append(Token("KW", word, line_no, idx + 1))
                else:
                    out.append(Token("IDENT", word, line_no, idx + 1))
                idx += len(word)
                continue
            two = line_str[idx:idx + 2]
            if two in _TWO_CHAR_OPS:
                out.append(Token("OP", two, line_no, idx + 1))
                idx += 2
                continue
            if c in _SINGLE_CHAR_OPS:
                out.append(Token("OP", c, line_no, idx + 1))
                idx += 1
                continue
            raise PineValidationError(
                f"Unexpected character '{c}' on line {line_no}.",
                line=line_no,
                snippet=raw_lines[line_no - 1].strip() if line_no <= len(raw_lines) else "",
            )
        return out

    def _is_block_header_line(ltoks: List[Token]) -> bool:
        if not ltoks:
            return False
        first = ltoks[0]
        if first.kind == "KW" and first.value in ("if", "else", "for", "while", "switch"):
            return True
        if any(t.kind == "OP" and t.value == "=>" for t in ltoks) and ltoks[-1].value == "=>":
            return True
        return False

    for line_idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        # Measure leading whitespace (tabs treated as 4 spaces, standard in TradingView)
        expanded = raw_line.replace("\t", "    ")
        indent = len(expanded) - len(expanded.lstrip(" "))
        ltoks = _scan_line_tokens(expanded.lstrip(" "), line_idx)
        if not ltoks:
            continue

        # Leading continuation operator at start of line (e.g. `.` or `?` or `:` or binary op)
        starts_cont = (
            ltoks[0].kind in ("OP", "KW")
            and ltoks[0].value in ("?", ":", "+", "*", "/", "%", "and", "or", "==", "!=", "<", "<=", ">", ">=", ")", "]", "}")
        )

        if paren_depth == 0:
            is_pine_wrapping_cont = (
                prev_line_ended_cont
                or starts_cont
                or (
                    not prev_line_was_block_header
                    and indent > indent_stack[-1]
                    and (indent % 4 != 0)
                )
            )
            if not is_pine_wrapping_cont:
                # Terminate previous statement cleanly
                if tokens and tokens[-1].kind != "NEWLINE":
                    tokens.append(Token("NEWLINE", "\n", line_idx - 1, 1))
                if indent > indent_stack[-1]:
                    indent_stack.append(indent)
                    tokens.append(Token("INDENT", indent, line_idx, 1))
                else:
                    while indent < indent_stack[-1]:
                        indent_stack.pop()
                        tokens.append(Token("DEDENT", indent_stack[-1], line_idx, 1))
                    if indent != indent_stack[-1]:
                        # Allow non-4-multiple dedent align by warning/fixing if closing previous custom indent, else raise
                        indent_stack.append(indent)
                        tokens.append(Token("INDENT", indent, line_idx, 1))

        # Append tokens while updating paren_depth
        depth_at_line_end = paren_depth
        for tk in ltoks:
            if tk.kind == "OP" and tk.value in ("(", "[", "{"):
                depth_at_line_end += 1
            elif tk.kind == "OP" and tk.value in (")", "]", "}"):
                depth_at_line_end -= 1
            tokens.append(tk)

        paren_depth = depth_at_line_end
        if paren_depth == 0:
            last_tk = ltoks[-1]
            prev_line_ended_cont = (
                last_tk.kind in ("OP", "KW") and last_tk.value in _TRAILING_CONTINUATION_VALUES
            )
            prev_line_was_block_header = _is_block_header_line(ltoks) and not prev_line_ended_cont
        else:
            prev_line_ended_cont = True
            prev_line_was_block_header = False

    if prev_line_ended_cont and tokens and tokens[-1].value != "=>":
        bad = tokens[-1]
        raise PineValidationError(
            f"Incomplete script: expression ends abruptly with trailing '{bad.value}' on line {bad.line}.",
            line=bad.line,
            snippet=raw_lines[bad.line - 1].strip() if bad.line <= len(raw_lines) else "",
        )

    if tokens and tokens[-1].kind != "NEWLINE":
        tokens.append(Token("NEWLINE", "\n", len(lines), 1))
    while len(indent_stack) > 1:
        indent_stack.pop()
        tokens.append(Token("DEDENT", 0, len(lines), 1))
    tokens.append(Token("EOF", "", len(lines), 1))
    return tokens, meta


# ---------------------------------------------------------------------------
# AST Node Definitions
# ---------------------------------------------------------------------------

@dataclass
class Expr:
    line: int = 0


@dataclass
class Literal(Expr):
    value: Any = None


@dataclass
class Ident(Expr):
    name: str = ""


@dataclass
class Member(Expr):
    obj: Expr = field(default_factory=Expr)
    attr: str = ""


@dataclass
class Subscript(Expr):
    obj: Expr = field(default_factory=Expr)
    index: Expr = field(default_factory=Expr)


@dataclass
class TupleExpr(Expr):
    items: List[Expr] = field(default_factory=list)


@dataclass
class UnaryOp(Expr):
    op: str = ""
    operand: Expr = field(default_factory=Expr)


@dataclass
class BinOp(Expr):
    op: str = ""
    left: Expr = field(default_factory=Expr)
    right: Expr = field(default_factory=Expr)


@dataclass
class Ternary(Expr):
    cond: Expr = field(default_factory=Expr)
    true_expr: Expr = field(default_factory=Expr)
    false_expr: Expr = field(default_factory=Expr)


@dataclass
class CallArg:
    name: Optional[str]
    value: Expr


@dataclass
class Call(Expr):
    func: Expr = field(default_factory=Expr)
    args: List[CallArg] = field(default_factory=list)
    call_id: int = 0


@dataclass
class IfExpr(Expr):
    branches: List[Tuple[Expr, List["Stmt"]]] = field(default_factory=list)
    else_body: List["Stmt"] = field(default_factory=list)


@dataclass
class Stmt:
    line: int = 0


@dataclass
class AssignStmt(Stmt):
    targets: List[str] = field(default_factory=list)
    is_tuple: bool = False
    op: str = "="  # "=", ":=", "+=", "-=", "*=", "/=", "%="
    is_var: bool = False
    expr: Expr = field(default_factory=Expr)


@dataclass
class IfStmt(Stmt):
    branches: List[Tuple[Expr, List[Stmt]]] = field(default_factory=list)
    else_body: List[Stmt] = field(default_factory=list)


@dataclass
class ForStmt(Stmt):
    var_name: str = ""
    start_expr: Expr = field(default_factory=Expr)
    end_expr: Expr = field(default_factory=Expr)
    step_expr: Optional[Expr] = None
    body: List[Stmt] = field(default_factory=list)


@dataclass
class SwitchStmt(Stmt):
    subject: Optional[Expr] = None
    cases: List[Tuple[Optional[Expr], List[Stmt]]] = field(default_factory=list)


@dataclass
class FuncDefStmt(Stmt):
    name: str = ""
    params: List[Tuple[str, Optional[Expr]]] = field(default_factory=list)
    body: List[Stmt] = field(default_factory=list)


@dataclass
class ExprStmt(Stmt):
    expr: Expr = field(default_factory=Expr)


@dataclass
class ControlFlowStmt(Stmt):
    kind: str = "break"  # break or continue


@dataclass
class TypeDefStmt(Stmt):
    name: str = ""
    fields: List[AssignStmt] = field(default_factory=list)


@dataclass
class FieldAssignStmt(Stmt):
    obj_name: str = ""
    attr_name: str = ""
    op: str = ":="
    expr: Expr = field(default_factory=Expr)


# ---------------------------------------------------------------------------
# Recursive-Descent Pine Parser
# ---------------------------------------------------------------------------

class PineParser:
    def __init__(self, tokens: List[Token], raw_lines: List[str]):
        self.tokens = tokens
        self.raw_lines = raw_lines
        self.pos = 0
        self._call_counter = 0
        self._udt_names: set[str] = set()

    def _next_call_id(self) -> int:
        self._call_counter += 1
        return self._call_counter

    def cur(self, offset: int = 0) -> Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def advance(self) -> Token:
        tk = self.cur()
        self.pos += 1
        return tk

    def match(self, kind: str, value: Any = None) -> Optional[Token]:
        tk = self.cur()
        if tk.kind == kind and (value is None or tk.value == value):
            self.pos += 1
            return tk
        return None

    def expect(self, kind: str, value: Any = None, msg: str = "") -> Token:
        tk = self.cur()
        if tk.kind == kind and (value is None or tk.value == value):
            self.pos += 1
            return tk
        ln = tk.line
        snip = self.raw_lines[ln - 1].strip() if 1 <= ln <= len(self.raw_lines) else ""
        detail = msg or f"Expected {value or kind}, got '{tk.value or tk.kind}'"
        raise PineValidationError(f"Syntax error on line {ln}: {detail}", line=ln, snippet=snip)

    def _skip_newlines(self) -> None:
        while self.cur().kind == "NEWLINE":
            self.advance()

    def parse_program(self) -> List[Stmt]:
        stmts: List[Stmt] = []
        self._skip_newlines()
        while self.cur().kind != "EOF":
            stmts.append(self.parse_stmt())
            self._skip_newlines()
        return stmts

    def parse_block(self, context_kw: str) -> List[Stmt]:
        self._skip_newlines()
        if not self.match("INDENT"):
            tk = self.cur()
            ln = max(1, tk.line - 1)
            snip = self.raw_lines[ln - 1].strip() if 1 <= ln <= len(self.raw_lines) else ""
            raise PineValidationError(
                f"Incomplete '{context_kw}' block around line {ln}: expected indented body.",
                line=ln,
                snippet=snip,
            )
        body: List[Stmt] = []
        self._skip_newlines()
        while self.cur().kind not in ("DEDENT", "EOF"):
            body.append(self.parse_stmt())
            self._skip_newlines()
        if self.cur().kind == "DEDENT":
            self.advance()
        if not body:
            tk = self.cur()
            raise PineValidationError(f"Empty '{context_kw}' block on line {tk.line}.", line=tk.line)
        return body

    def parse_stmt(self) -> Stmt:
        self._skip_newlines()
        tk = self.cur()

        # Skip optional 'export' prefix
        if tk.kind == "KW" and tk.value == "export":
            self.advance()
            tk = self.cur()

        if tk.kind == "KW" and tk.value in ("break", "continue"):
            self.advance()
            self._consume_stmt_end()
            return ControlFlowStmt(line=tk.line, kind=tk.value)

        if tk.kind == "KW" and tk.value == "if":
            return self.parse_if_stmt()

        if tk.kind == "KW" and tk.value == "for":
            return self.parse_for_stmt()

        if tk.kind == "KW" and tk.value == "switch":
            return self.parse_switch_stmt()

        # Skip optional 'import' declarations cleanly (e.g. import TradingView/ta/7)
        if tk.kind == "KW" and tk.value == "import":
            self.advance()
            while self.cur().kind not in ("NEWLINE", "EOF", "DEDENT"):
                self.advance()
            self._consume_stmt_end()
            return ExprStmt(line=tk.line, expr=Literal(line=tk.line, value=NA))

        # Parse user custom type / UDT definitions cleanly (e.g. `type Trade`)
        if tk.kind == "KW" and tk.value == "type":
            self.advance()
            tname_tk = self.expect("IDENT", msg="type name after 'type'")
            tname = str(tname_tk.value)
            self._udt_names.add(tname)
            self._consume_stmt_end()
            fields_raw = self.parse_block(f"type {tname}") if self.cur().kind == "INDENT" else []
            fields = [f for f in fields_raw if isinstance(f, AssignStmt)]
            return TypeDefStmt(line=tk.line, name=tname, fields=fields)

        # Tuple destructuring: [a, b, ...] = expr
        if tk.kind == "OP" and tk.value == "[":
            saved = self.pos
            try:
                self.advance()
                names: List[str] = []
                while True:
                    # Optional type prefix inside destructuring
                    if self.cur().kind == "IDENT" and self.cur().value in _TYPE_KEYWORDS and self.cur(1).kind == "IDENT":
                        self.advance()
                    id_tk = self.expect("IDENT", msg="variable name inside tuple destructuring")
                    names.append(str(id_tk.value))
                    if self.match("OP", ","):
                        continue
                    self.expect("OP", "]")
                    break
                if self.cur().kind == "OP" and self.cur().value in ("=", ":="):
                    op_tk = self.advance()
                    expr = self.parse_expr()
                    self._consume_stmt_end()
                    return AssignStmt(line=tk.line, targets=names, is_tuple=True, op=op_tk.value, expr=expr)
            except PineValidationError:
                pass
            self.pos = saved

        # Check for var / varip or optional type qualifier + assignment or function def
        saved = self.pos
        is_var = False
        if self.cur().kind == "KW" and self.cur().value in ("var", "varip"):
            is_var = True
            self.advance()

        # Skip optional type annotations like `series float`, `bool`, `Trade`, `int[]`, etc.
        while self.cur().kind == "IDENT" and (self.cur().value in _TYPE_KEYWORDS or self.cur().value in self._udt_names):
            if self.cur(1).kind == "OP" and self.cur(1).value == "<":
                # Generic type like array<float>
                self.advance()
                depth = 0
                while self.cur().kind not in ("EOF", "NEWLINE"):
                    if self.cur().value == "<":
                        depth += 1
                    elif self.cur().value == ">":
                        depth -= 1
                        if depth <= 0:
                            self.advance()
                            break
                    self.advance()
                continue
            if self.cur(1).kind == "IDENT":
                self.advance()
                if self.cur().kind == "OP" and self.cur().value == "[" and self.cur(1).value == "]":
                    self.advance()
                    self.advance()
                continue
            break

        # Function definition: name(a, b=1) => ...
        if self.cur().kind == "IDENT" and self.cur(1).kind == "OP" and self.cur(1).value == "(":
            func_pos = self.pos
            fname = str(self.advance().value)
            if self._looks_like_func_def():
                self.advance()  # '('
                params: List[Tuple[str, Optional[Expr]]] = []
                while not (self.cur().kind == "OP" and self.cur().value == ")"):
                    while self.cur().kind == "IDENT" and (self.cur().value in _TYPE_KEYWORDS or self.cur().value in self._udt_names) and self.cur(1).kind == "IDENT":
                        self.advance()
                    p_tk = self.expect("IDENT", msg="function parameter name")
                    default_expr: Optional[Expr] = None
                    if self.match("OP", "="):
                        default_expr = self.parse_expr()
                    params.append((str(p_tk.value), default_expr))
                    if not self.match("OP", ","):
                        break
                self.expect("OP", ")")
                self.expect("OP", "=>")
                if self.cur().kind in ("NEWLINE", "INDENT"):
                    body = self.parse_block(f"function {fname}")
                else:
                    body_expr = self.parse_expr()
                    self._consume_stmt_end()
                    body = [ExprStmt(line=tk.line, expr=body_expr)]
                return FuncDefStmt(line=tk.line, name=fname, params=params, body=body)
            self.pos = func_pos

        # UDT field assignment: obj.attr := expr
        if (
            self.cur().kind == "IDENT"
            and self.cur(1).kind == "OP" and self.cur(1).value == "."
            and self.cur(2).kind == "IDENT"
            and self.cur(3).kind == "OP" and self.cur(3).value in (":=", "=", "+=", "-=", "*=", "/=", "%=")
        ):
            obj_n = str(self.advance().value)
            self.advance()  # '.'
            attr_n = str(self.advance().value)
            op_val = str(self.advance().value)
            expr = self.parse_expr()
            self._consume_stmt_end()
            return FieldAssignStmt(line=tk.line, obj_name=obj_n, attr_name=attr_n, op=op_val, expr=expr)

        # Variable declaration / assignment: ident (= | := | += | -= | *= | /= | %=) expr
        if self.cur().kind == "IDENT" and self.cur(1).kind == "OP" and self.cur(1).value in ("=", ":=", "+=", "-=", "*=", "/=", "%="):
            target = str(self.advance().value)
            op_val = str(self.advance().value)
            expr = self.parse_expr()
            self._consume_stmt_end()
            return AssignStmt(line=tk.line, targets=[target], is_tuple=False, op=op_val, is_var=is_var, expr=expr)

        # Fallback: rewind before var/type if it was just an expression statement
        self.pos = saved
        expr = self.parse_expr()
        self._consume_stmt_end()
        return ExprStmt(line=tk.line, expr=expr)

    def _looks_like_func_def(self) -> bool:
        """Lookahead from '(' to verify matching ')' is immediately followed by '=>'."""
        i = self.pos
        depth = 0
        while i < len(self.tokens):
            t = self.tokens[i]
            if t.kind == "EOF":
                return False
            if t.kind == "OP" and t.value == "(":
                depth += 1
            elif t.kind == "OP" and t.value == ")":
                depth -= 1
                if depth == 0:
                    nxt = self.tokens[i + 1] if i + 1 < len(self.tokens) else Token("EOF", "", t.line, 1)
                    return nxt.kind == "OP" and nxt.value == "=>"
            i += 1
        return False

    def _consume_stmt_end(self) -> None:
        tk = self.cur()
        if tk.kind in ("NEWLINE", "DEDENT", "EOF"):
            if tk.kind == "NEWLINE":
                self.advance()
            return
        ln = tk.line
        snip = self.raw_lines[ln - 1].strip() if 1 <= ln <= len(self.raw_lines) else ""
        raise PineValidationError(
            f"Unexpected token '{tk.value}' on line {ln}.",
            line=ln,
            snippet=snip,
        )

    def parse_if_stmt(self) -> IfStmt:
        start_tk = self.expect("KW", "if")
        branches: List[Tuple[Expr, List[Stmt]]] = []
        cond = self.parse_expr()
        body = self.parse_block("if")
        branches.append((cond, body))
        else_body: List[Stmt] = []
        while True:
            self._skip_newlines()
            if self.cur().kind == "KW" and self.cur().value == "else":
                else_tk = self.advance()
                if self.cur().kind == "KW" and self.cur().value == "if":
                    self.advance()
                    c2 = self.parse_expr()
                    b2 = self.parse_block("else if")
                    branches.append((c2, b2))
                else:
                    else_body = self.parse_block("else")
                    break
            else:
                break
        return IfStmt(line=start_tk.line, branches=branches, else_body=else_body)

    def parse_for_stmt(self) -> ForStmt:
        start_tk = self.expect("KW", "for")
        var_tk = self.expect("IDENT", msg="loop variable after 'for'")
        if self.match("OP", "="):
            s_expr = self.parse_expr()
            self.expect("KW", "to", msg="'to' in for-loop range")
            e_expr = self.parse_expr()
            step_expr = self.parse_expr() if self.match("KW", "by") else None
            body = self.parse_block("for")
            return ForStmt(
                line=start_tk.line,
                var_name=str(var_tk.value),
                start_expr=s_expr,
                end_expr=e_expr,
                step_expr=step_expr,
                body=body,
            )
        raise PineValidationError(
            f"Unsupported 'for' loop syntax on line {start_tk.line}.",
            line=start_tk.line,
        )

    def parse_switch_stmt(self) -> SwitchStmt:
        start_tk = self.expect("KW", "switch")
        subject: Optional[Expr] = None
        if self.cur().kind not in ("NEWLINE", "INDENT"):
            subject = self.parse_expr()
        self._skip_newlines()
        self.expect("INDENT", msg="indented switch cases")
        cases: List[Tuple[Optional[Expr], List[Stmt]]] = []
        self._skip_newlines()
        while self.cur().kind not in ("DEDENT", "EOF"):
            if self.match("OP", "=>"):
                case_expr: Optional[Expr] = None
            else:
                case_expr = self.parse_expr()
                self.expect("OP", "=>", msg="expected '=>' after switch case value")
            if self.cur().kind in ("NEWLINE", "INDENT"):
                c_body = self.parse_block("switch case")
            else:
                ex = self.parse_expr()
                self._consume_stmt_end()
                c_body = [ExprStmt(line=ex.line, expr=ex)]
            cases.append((case_expr, c_body))
            self._skip_newlines()
        if self.cur().kind == "DEDENT":
            self.advance()
        return SwitchStmt(line=start_tk.line, subject=subject, cases=cases)

    # Expressions -----------------------------------------------------------

    def parse_expr(self) -> Expr:
        if self.cur().kind == "KW" and self.cur().value == "if":
            if_st = self.parse_if_stmt()
            return IfExpr(line=if_st.line, branches=if_st.branches, else_body=if_st.else_body)
        return self.parse_ternary()

    def parse_ternary(self) -> Expr:
        cond = self.parse_or()
        if self.match("OP", "?"):
            t_expr = self.parse_ternary()
            self.expect("OP", ":", msg="expected ':' in ternary expression '? :'")
            f_expr = self.parse_ternary()
            return Ternary(line=cond.line, cond=cond, true_expr=t_expr, false_expr=f_expr)
        return cond

    def parse_or(self) -> Expr:
        expr = self.parse_and()
        while self.cur().kind == "KW" and self.cur().value == "or":
            op = str(self.advance().value)
            right = self.parse_and()
            expr = BinOp(line=expr.line, op=op, left=expr, right=right)
        return expr

    def parse_and(self) -> Expr:
        expr = self.parse_not()
        while self.cur().kind == "KW" and self.cur().value == "and":
            op = str(self.advance().value)
            right = self.parse_not()
            expr = BinOp(line=expr.line, op=op, left=expr, right=right)
        return expr

    def parse_not(self) -> Expr:
        if self.cur().kind == "KW" and self.cur().value == "not":
            tk = self.advance()
            return UnaryOp(line=tk.line, op="not", operand=self.parse_not())
        return self.parse_cmp()

    def parse_cmp(self) -> Expr:
        expr = self.parse_add()
        while self.cur().kind == "OP" and self.cur().value in ("==", "!=", "<", "<=", ">", ">="):
            op = str(self.advance().value)
            right = self.parse_add()
            expr = BinOp(line=expr.line, op=op, left=expr, right=right)
        return expr

    def parse_add(self) -> Expr:
        expr = self.parse_mul()
        while self.cur().kind == "OP" and self.cur().value in ("+", "-"):
            op = str(self.advance().value)
            right = self.parse_mul()
            expr = BinOp(line=expr.line, op=op, left=expr, right=right)
        return expr

    def parse_mul(self) -> Expr:
        expr = self.parse_unary()
        while self.cur().kind == "OP" and self.cur().value in ("*", "/", "%"):
            op = str(self.advance().value)
            right = self.parse_unary()
            expr = BinOp(line=expr.line, op=op, left=expr, right=right)
        return expr

    def parse_unary(self) -> Expr:
        if self.cur().kind == "OP" and self.cur().value in ("+", "-"):
            tk = self.advance()
            return UnaryOp(line=tk.line, op=str(tk.value), operand=self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self) -> Expr:
        expr = self.parse_atom()
        while True:
            if self.match("OP", "."):
                attr_tk = self.expect("IDENT", msg="attribute name after '.'")
                expr = Member(line=attr_tk.line, obj=expr, attr=str(attr_tk.value))
            elif self.match("OP", "("):
                args: List[CallArg] = []
                while not (self.cur().kind == "OP" and self.cur().value == ")"):
                    if self.cur().kind == "IDENT" and self.cur(1).kind == "OP" and self.cur(1).value == "=":
                        arg_name = str(self.advance().value)
                        self.advance()  # '='
                        arg_val = self.parse_expr()
                        args.append(CallArg(name=arg_name, value=arg_val))
                    else:
                        arg_val = self.parse_expr()
                        args.append(CallArg(name=None, value=arg_val))
                    if not self.match("OP", ","):
                        break
                self.expect("OP", ")", msg="expected ')' closing function call")
                expr = Call(line=expr.line, func=expr, args=args, call_id=self._next_call_id())
            elif self.match("OP", "["):
                idx_expr = self.parse_expr()
                self.expect("OP", "]", msg="expected ']' closing series history subscript")
                expr = Subscript(line=expr.line, obj=expr, index=idx_expr)
            else:
                break
        return expr

    def parse_atom(self) -> Expr:
        tk = self.cur()
        if tk.kind == "NUMBER":
            self.advance()
            return Literal(line=tk.line, value=tk.value)
        if tk.kind == "STRING":
            self.advance()
            return Literal(line=tk.line, value=tk.value)
        if tk.kind == "KW":
            if tk.value == "true":
                self.advance()
                return Literal(line=tk.line, value=True)
            if tk.value == "false":
                self.advance()
                return Literal(line=tk.line, value=False)
            if tk.value == "na":
                self.advance()
                if self.cur().kind == "OP" and self.cur().value == "(":
                    return Ident(line=tk.line, name="na")
                return Literal(line=tk.line, value=NA)
        if tk.kind == "IDENT":
            self.advance()
            return Ident(line=tk.line, name=str(tk.value))
        if self.match("OP", "("):
            inner = self.parse_expr()
            self.expect("OP", ")", msg="expected ')'")
            return inner
        if self.match("OP", "["):
            items: List[Expr] = []
            while not (self.cur().kind == "OP" and self.cur().value == "]"):
                items.append(self.parse_expr())
                if not self.match("OP", ","):
                    break
            self.expect("OP", "]", msg="expected ']'")
            return TupleExpr(line=tk.line, items=items)

        ln = tk.line
        snip = self.raw_lines[ln - 1].strip() if 1 <= ln <= len(self.raw_lines) else ""
        raise PineValidationError(
            f"Unexpected token '{tk.value or tk.kind}' while parsing expression on line {ln}.",
            line=ln,
            snippet=snip,
        )


# ---------------------------------------------------------------------------
# AST Static Analysis: Header Settings, Inputs & Signal/Label Classification
# ---------------------------------------------------------------------------

def _expr_to_dotted(expr: Expr) -> Optional[str]:
    if isinstance(expr, Ident):
        return expr.name
    if isinstance(expr, Member):
        p = _expr_to_dotted(expr.obj)
        return f"{p}.{expr.attr}" if p else None
    return None


def _static_eval_literal(expr: Expr) -> Any:
    if isinstance(expr, Literal):
        return expr.value
    if isinstance(expr, UnaryOp):
        v = _static_eval_literal(expr.operand)
        if isinstance(v, (int, float)) and expr.op == "-":
            return -v
        if isinstance(v, (int, float)) and expr.op == "+":
            return v
    if isinstance(expr, Member):
        return _expr_to_dotted(expr)
    if isinstance(expr, TupleExpr):
        return [_static_eval_literal(x) for x in expr.items]
    if isinstance(expr, Call):
        fn = _expr_to_dotted(expr.func) or ""
        if fn == "timestamp" and expr.args:
            return _parse_timestamp_arg(_static_eval_literal(expr.args[0].value))
        if fn == "color.new" and expr.args:
            return _static_eval_literal(expr.args[0].value)
    return None


def _extract_call_arg(call: Call, pos_idx: int, *names: str) -> Optional[Expr]:
    for a in call.args:
        if a.name in names:
            return a.value
    pos_args = [a for a in call.args if a.name is None]
    if 0 <= pos_idx < len(pos_args):
        return pos_args[pos_idx].value
    return None


def _classify_label_intent(
    text_val: Optional[str],
    title_val: Optional[str],
    style_val: Optional[str],
    location_val: Optional[str],
    color_val: Optional[str],
    cond_hint: str = "",
) -> Optional[str]:
    """
    Classifies a TradingView plotshape / plotchar / label.new / alertcondition call
    into 'BUY' (long entry/add), 'SELL' (exit/short), or None (neutral decoration).
    """
    txt = f"{text_val or ''} {title_val or ''}".strip().lower()
    buy_words = ("buy", "long", "enter", "entry", "add", "bull", "up", "call")
    sell_words = ("sell", "short", "exit", "close", "bear", "down", "tp", "sl", "stop", "put")

    if any(re.search(rf"\b{w}\b", txt) or w in txt for w in buy_words):
        return "BUY"
    if any(re.search(rf"\b{w}\b", txt) or w in txt for w in sell_words):
        return "SELL"

    st = str(style_val or "").lower()
    loc = str(location_val or "").lower()
    col = str(color_val or "").lower()
    if any(k in st for k in ("triangleup", "arrowup", "label_up")) or "belowbar" in loc:
        if "red" in col or "orange" in col or "sell" in cond_hint.lower() or "exit" in cond_hint.lower():
            return "SELL"
        return "BUY"
    if any(k in st for k in ("triangledown", "arrowdown", "label_down")) or "abovebar" in loc:
        if "green" in col or "lime" in col or "buy" in cond_hint.lower() or "long" in cond_hint.lower():
            return "BUY"
        return "SELL"

    ch = cond_hint.lower()
    if any(k in ch for k in ("buy", "long", "entry", "add", "bull")):
        return "BUY"
    if any(k in ch for k in ("sell", "short", "exit", "close", "bear")):
        return "SELL"
    return None


def inspect_pine_ast(stmts: List[Stmt], meta: Dict[str, Any]) -> Dict[str, Any]:
    """Walks parsed AST to extract header settings, inputs, and signal mechanisms."""
    script_type: Optional[str] = None
    title: str = "Untitled TradingView Script"
    strategy_cfg: Dict[str, Any] = {
        "initial_capital": 100000.0,
        "default_qty_type": "strategy.percent_of_equity",
        "default_qty_value": 100.0,
        "pyramiding": 1,
        "commission_value": 0.1,
        "slippage": 1,
        "process_orders_on_close": False,
    }
    inputs: List[Dict[str, Any]] = []
    strategy_calls: List[str] = []
    label_signals: List[Dict[str, Any]] = []
    signal_vars: List[Dict[str, str]] = []
    assigned_names: set[str] = set()
    user_funcs: set[str] = set()

    def _walk_expr(ex: Expr, cond_ctx: str = "") -> None:
        if isinstance(ex, Call):
            fn = _expr_to_dotted(ex.func) or ""
            if fn in ("strategy", "indicator", "study"):
                nonlocal script_type, title
                script_type = "strategy" if fn == "strategy" else "indicator"
                t_ex = _extract_call_arg(ex, 0, "title")
                if t_ex:
                    tv = _static_eval_literal(t_ex)
                    if isinstance(tv, str) and tv:
                        title = tv
                if fn == "strategy":
                    for key in (
                        "initial_capital", "default_qty_type", "default_qty_value",
                        "pyramiding", "commission_value", "slippage", "process_orders_on_close",
                    ):
                        ke = _extract_call_arg(ex, -1, key)
                        if ke is not None:
                            kv = _static_eval_literal(ke)
                            if kv is not None:
                                strategy_cfg[key] = kv
            elif fn.startswith("strategy."):
                strategy_calls.append(fn)
            elif fn in ("plotshape", "plotchar", "plotarrow", "label.new", "alertcondition"):
                t_val = _static_eval_literal(_extract_call_arg(ex, 1 if fn == "alertcondition" else -1, "title") or Literal())
                txt_val = _static_eval_literal(_extract_call_arg(ex, 2 if fn == "label.new" else -1, "text", "message") or Literal())
                st_val = _static_eval_literal(_extract_call_arg(ex, -1, "style") or Literal())
                loc_val = _static_eval_literal(_extract_call_arg(ex, -1, "location", "yloc") or Literal())
                col_val = _static_eval_literal(_extract_call_arg(ex, -1, "color") or Literal())
                use_st = None if fn == "label.new" else (str(st_val) if st_val is not None else None)
                intent = _classify_label_intent(
                    str(txt_val) if txt_val is not None else None,
                    str(t_val) if t_val is not None else None,
                    use_st,
                    str(loc_val) if loc_val is not None else None,
                    str(col_val) if col_val is not None else None,
                    cond_hint="" if fn == "label.new" else cond_ctx,
                )
                if intent:
                    label_signals.append({
                        "call_id": ex.call_id,
                        "fn": fn,
                        "intent": intent,
                        "label": str(txt_val or t_val or intent),
                        "line": ex.line,
                    })
            for a in ex.args:
                _walk_expr(a.value, cond_ctx=cond_ctx)
        elif isinstance(ex, BinOp):
            _walk_expr(ex.left, cond_ctx)
            _walk_expr(ex.right, cond_ctx)
        elif isinstance(ex, UnaryOp):
            _walk_expr(ex.operand, cond_ctx)
        elif isinstance(ex, Ternary):
            _walk_expr(ex.cond, cond_ctx)
            _walk_expr(ex.true_expr, cond_ctx)
            _walk_expr(ex.false_expr, cond_ctx)
        elif isinstance(ex, Member):
            _walk_expr(ex.obj, cond_ctx)
        elif isinstance(ex, Subscript):
            _walk_expr(ex.obj, cond_ctx)
            _walk_expr(ex.index, cond_ctx)
        elif isinstance(ex, TupleExpr):
            for it in ex.items:
                _walk_expr(it, cond_ctx)
        elif isinstance(ex, IfExpr):
            for br_c, br_b in ex.branches:
                _walk_expr(br_c, cond_ctx)
                _walk_stmts(br_b, cond_ctx=_expr_to_dotted(br_c) or cond_ctx)
            _walk_stmts(ex.else_body, cond_ctx=cond_ctx)

    def _walk_stmts(st_list: List[Stmt], cond_ctx: str = "") -> None:
        for st in st_list:
            if isinstance(st, AssignStmt):
                for tgt in st.targets:
                    assigned_names.add(tgt)
                    tl = tgt.lower()
                    if any(k in tl for k in ("buy", "longcond", "long_cond", "longsignal", "baseentry", "entrycond")):
                        signal_vars.append({"name": tgt, "intent": "BUY"})
                    elif any(k in tl for k in ("sell", "shortcond", "short_cond", "sellsignal", "exitsignal", "exitcond")):
                        signal_vars.append({"name": tgt, "intent": "SELL"})
                # Check input.* declaration
                if isinstance(st.expr, Call) and not st.is_tuple and len(st.targets) == 1:
                    fn = _expr_to_dotted(st.expr.func) or ""
                    if fn == "input" or fn.startswith("input."):
                        def_ex = _extract_call_arg(st.expr, 0, "defval")
                        title_ex = _extract_call_arg(st.expr, 1, "title")
                        opts_ex = _extract_call_arg(st.expr, -1, "options")
                        min_ex = _extract_call_arg(st.expr, -1, "minval")
                        max_ex = _extract_call_arg(st.expr, -1, "maxval")
                        step_ex = _extract_call_arg(st.expr, -1, "step")
                        default_val = _static_eval_literal(def_ex) if def_ex else None
                        inp_type = fn.split(".", 1)[1] if "." in fn else (
                            "bool" if isinstance(default_val, bool)
                            else "int" if isinstance(default_val, int)
                            else "float" if isinstance(default_val, float)
                            else "string"
                        )
                        inputs.append({
                            "name": st.targets[0],
                            "type": inp_type,
                            "title": str(_static_eval_literal(title_ex) or st.targets[0]) if title_ex else st.targets[0],
                            "default": default_val,
                            "options": _static_eval_literal(opts_ex) if opts_ex else None,
                            "minval": _static_eval_literal(min_ex) if min_ex else None,
                            "maxval": _static_eval_literal(max_ex) if max_ex else None,
                            "step": _static_eval_literal(step_ex) if step_ex else None,
                            "line": st.line,
                        })
                _walk_expr(st.expr, cond_ctx=cond_ctx)
            elif isinstance(st, IfStmt):
                for br_c, br_b in st.branches:
                    _walk_expr(br_c, cond_ctx)
                    _walk_stmts(br_b, cond_ctx=_expr_to_dotted(br_c) or cond_ctx)
                _walk_stmts(st.else_body, cond_ctx=cond_ctx)
            elif isinstance(st, ForStmt):
                assigned_names.add(st.var_name)
                _walk_expr(st.start_expr, cond_ctx)
                _walk_expr(st.end_expr, cond_ctx)
                _walk_stmts(st.body, cond_ctx=cond_ctx)
            elif isinstance(st, SwitchStmt):
                if st.subject:
                    _walk_expr(st.subject, cond_ctx)
                for _, cb in st.cases:
                    _walk_stmts(cb, cond_ctx=cond_ctx)
            elif isinstance(st, FuncDefStmt):
                user_funcs.add(st.name)
                _walk_stmts(st.body, cond_ctx=cond_ctx)
            elif isinstance(st, ExprStmt):
                _walk_expr(st.expr, cond_ctx=cond_ctx)

    _walk_stmts(stmts)

    has_strategy_orders = any(
        fn in ("strategy.entry", "strategy.order", "strategy.close", "strategy.close_all", "strategy.exit")
        for fn in strategy_calls
    )
    has_label_buys = any(s["intent"] == "BUY" for s in label_signals)
    has_label_sells = any(s["intent"] == "SELL" for s in label_signals)
    has_var_buys = any(v["intent"] == "BUY" for v in signal_vars)
    has_var_sells = any(v["intent"] == "SELL" for v in signal_vars)

    if has_strategy_orders:
        signal_mode = "STRATEGY_ORDERS"
    elif has_label_buys or has_label_sells:
        signal_mode = "LABEL_PLOTSHAPE_SIGNALS"
    elif has_var_buys or has_var_sells:
        signal_mode = "BOOLEAN_SIGNAL_VARS"
    else:
        raise PineValidationError(
            "Script syntax looks valid, but NO entry/exit orders, BUY/SELL plotshapes, labels, "
            "or alertcondition signals were found. Paste a complete strategy or buy/sell signal script.",
            line=len(meta.get("raw_lines") or []),
        )

    return {
        "script_type": script_type or ("strategy" if has_strategy_orders else "indicator"),
        "title": title,
        "pine_version": meta.get("pine_version") or 5,
        "line_count": meta.get("line_count", 0),
        "strategy_config": strategy_cfg,
        "inputs": inputs,
        "signal_mode": signal_mode,
        "strategy_calls": sorted(set(strategy_calls)),
        "label_signals": label_signals,
        "signal_vars": signal_vars,
        "user_functions": sorted(user_funcs),
    }


# ---------------------------------------------------------------------------
# Streaming Stateful `ta.*` Indicators + VM Runtime
# ---------------------------------------------------------------------------

class PineVM:
    """
    Executes parsed Pine Script AST bar-by-bar over OHLCV series with exact
    TradingView semantics (`var`, `:=`, `history [n]`, streaming `ta.*` states,
    `strategy.entry/close_all/exit`, and label/plotshape signal capture).
    """

    def __init__(self, stmts: List[Stmt], meta_info: Dict[str, Any], input_overrides: Optional[Dict[str, Any]] = None):
        self.stmts = stmts
        self.meta_info = meta_info
        self.input_overrides = input_overrides or {}
        self._label_map: Dict[int, Dict[str, Any]] = {
            s["call_id"]: s for s in (meta_info.get("label_signals") or [])
        }
        self._func_defs: Dict[str, FuncDefStmt] = {
            st.name: st for st in stmts if isinstance(st, FuncDefStmt)
        }
        self._udt_defs: Dict[str, TypeDefStmt] = {
            st.name: st for st in stmts if isinstance(st, TypeDefStmt)
        }

    def run_on_bars(
        self,
        opens: List[float],
        highs: List[float],
        lows: List[float],
        closes: List[float],
        volumes: List[float],
        times_ms: List[float],
        eval_start_idx: int = 0,
        symbol: str = "",
        dry_run: bool = False,
        custom_initial_capital: Optional[float] = None,
        custom_commission_pct: Optional[float] = None,
        custom_slippage_ticks: Optional[int] = None,
        signal_direction_mode: str = "long_only",
    ) -> Dict[str, Any]:
        n = len(closes)
        if n == 0:
            return {"trades": [], "signals": [], "equity_curve": [], "open_position": None}

        cfg = self.meta_info["strategy_config"]
        init_cap = float(custom_initial_capital if custom_initial_capital is not None else cfg.get("initial_capital", 100000.0))
        qty_type = str(cfg.get("default_qty_type", "strategy.percent_of_equity"))
        qty_val = float(cfg.get("default_qty_value", 100.0) or 100.0)
        pyramiding = max(1, int(cfg.get("pyramiding", 1) or 1))
        comm_pct = float(custom_commission_pct if custom_commission_pct is not None else cfg.get("commission_value", 0.1))
        slip_pts = float(custom_slippage_ticks if custom_slippage_ticks is not None else cfg.get("slippage", 0)) * 0.05
        process_on_close = bool(cfg.get("process_orders_on_close", False))
        signal_mode = self.meta_info["signal_mode"]

        # Precomputed derived bar series
        hl2 = [(highs[i] + lows[i]) * 0.5 for i in range(n)]
        hlc3 = [(highs[i] + lows[i] + closes[i]) / 3.0 for i in range(n)]
        ohlc4 = [(opens[i] + highs[i] + lows[i] + closes[i]) * 0.25 for i in range(n)]
        hlcc4 = [(highs[i] + lows[i] + 2.0 * closes[i]) * 0.25 for i in range(n)]

        # Series history dictionary: name -> list of length n (filled up to bar t)
        series_store: Dict[str, List[Any]] = {}
        persisted_vars: set[str] = set()
        call_states: Dict[Tuple[int, str], Dict[str, Any]] = {}
        var_call_seq = 0  # unique key prefix per bar execution order isn't needed if call_id is unique; recursion depth suffices

        # Portfolio / position state for single-symbol simulation
        cash = init_cap
        pos_size = 0.0  # >0 long shares, <0 short shares
        pos_avg_px = 0.0
        open_legs: List[Dict[str, Any]] = []
        closed_trades: List[Dict[str, Any]] = []
        bar_signals: List[Dict[str, Any]] = []
        bar_events: List[Dict[str, Any]] = []
        pending_orders: List[Dict[str, Any]] = []
        active_exit_rule: Optional[Dict[str, Any]] = None  # from strategy.exit

        def _get_builtin_series(name: str, t: int, offset: int = 0) -> Any:
            idx = t - offset
            if idx < 0 or idx >= n:
                return NA
            if name == "close":
                return closes[idx]
            if name == "open":
                return opens[idx]
            if name == "high":
                return highs[idx]
            if name == "low":
                return lows[idx]
            if name == "volume":
                return volumes[idx]
            if name == "time" or name == "time_close":
                return times_ms[idx]
            if name == "hl2":
                return hl2[idx]
            if name == "hlc3":
                return hlc3[idx]
            if name == "ohlc4":
                return ohlc4[idx]
            if name == "hlcc4":
                return hlcc4[idx]
            if name == "bar_index":
                return idx
            if name == "last_bar_index":
                return n - 1
            return None

        def _lookup_var(name: str, t: int, scope: Optional[Dict[str, Any]] = None) -> Any:
            if scope is not None and name in scope:
                return scope[name]
            b = _get_builtin_series(name, t, 0)
            if b is not None:
                return b
            if name in series_store:
                return series_store[name][t]
            if name == "na":
                return NA
            if name == "timenow":
                return times_ms[-1]
            if name in ("year", "month", "dayofmonth", "dayofweek", "hour", "minute"):
                dt = datetime.fromtimestamp(times_ms[t] / 1000.0, tz=timezone.utc)
                return {
                    "year": dt.year, "month": dt.month, "dayofmonth": dt.day,
                    "dayofweek": ((dt.weekday() + 1) % 7) + 1, "hour": dt.hour, "minute": dt.minute,
                }[name]
            if name in _BUILTIN_CONSTANTS:
                return _BUILTIN_CONSTANTS[name]
            raise PineValidationError(f"Undefined variable '{name}'.")

        def _record_var(name: str, val: Any, t: int, scope: Optional[Dict[str, Any]] = None, is_rebind: bool = False) -> None:
            if scope is not None and (name in scope or not is_rebind):
                scope[name] = val
                return
            arr = series_store.get(name)
            if arr is None:
                arr = [NA] * n
                series_store[name] = arr
            arr[t] = val

        # --- Streaming TA state helpers ---
        def _get_state(cid: int, ctx_key: str) -> Dict[str, Any]:
            k = (cid, ctx_key)
            st = call_states.get(k)
            if st is None:
                st = {}
                call_states[k] = st
            return st

        def _ta_sma(st: Dict[str, Any], val: Any, length: int) -> Any:
            if length <= 1:
                return pine_float(val) if not is_na(val) else NA
            q = st.setdefault("q", deque())
            f = pine_float(val)
            if f is None:
                return NA
            q.append(f)
            s = st.get("sum", 0.0) + f
            if len(q) > length:
                s -= q.popleft()
            st["sum"] = s
            return (s / length) if len(q) == length else NA

        def _ta_ema(st: Dict[str, Any], val: Any, length: int) -> Any:
            f = pine_float(val)
            if f is None:
                return st.get("ema", NA)
            if length <= 1:
                st["ema"] = f
                return f
            prev = st.get("ema")
            if prev is None:
                buf = st.setdefault("seed", [])
                buf.append(f)
                if len(buf) >= length:
                    ema0 = sum(buf) / length
                    st["ema"] = ema0
                    return ema0
                return NA
            alpha = 2.0 / (length + 1.0)
            ema_val = alpha * f + (1.0 - alpha) * prev
            st["ema"] = ema_val
            return ema_val

        def _ta_rma(st: Dict[str, Any], val: Any, length: int) -> Any:
            f = pine_float(val)
            if f is None:
                return st.get("rma", NA)
            if length <= 1:
                st["rma"] = f
                return f
            prev = st.get("rma")
            if prev is None:
                buf = st.setdefault("seed", [])
                buf.append(f)
                if len(buf) >= length:
                    rma0 = sum(buf) / length
                    st["rma"] = rma0
                    return rma0
                return NA
            alpha = 1.0 / length
            rma_val = alpha * f + (1.0 - alpha) * prev
            st["rma"] = rma_val
            return rma_val

        def _ta_wma(st: Dict[str, Any], val: Any, length: int) -> Any:
            q = st.setdefault("q", deque())
            f = pine_float(val)
            if f is None:
                return NA
            q.append(f)
            if len(q) > length:
                q.popleft()
            if len(q) < length:
                return NA
            denom = length * (length + 1) * 0.5
            return sum((i + 1) * v for i, v in enumerate(q)) / denom

        def _ta_stdev(st: Dict[str, Any], val: Any, length: int) -> Any:
            q = st.setdefault("q", deque())
            f = pine_float(val)
            if f is None:
                return NA
            q.append(f)
            if len(q) > length:
                q.popleft()
            if len(q) < length:
                return NA
            mean = sum(q) / length
            var = sum((x - mean) ** 2 for x in q) / length
            return math.sqrt(max(0.0, var))

        def _ta_highest(st: Dict[str, Any], val: Any, length: int) -> Any:
            q = st.setdefault("q", deque())
            f = pine_float(val)
            q.append(f)
            if len(q) > length:
                q.popleft()
            valid = [x for x in q if x is not None]
            return max(valid) if len(q) == length and valid else (max(valid) if valid and length == 1 else NA)

        def _ta_lowest(st: Dict[str, Any], val: Any, length: int) -> Any:
            q = st.setdefault("q", deque())
            f = pine_float(val)
            q.append(f)
            if len(q) > length:
                q.popleft()
            valid = [x for x in q if x is not None]
            return min(valid) if len(q) == length and valid else (min(valid) if valid and length == 1 else NA)

        def _ta_tr(t: int, handle_na: bool = False) -> Any:
            h, l = highs[t], lows[t]
            if t == 0:
                return (h - l) if handle_na else NA
            pc = closes[t - 1]
            return max(h - l, abs(h - pc), abs(l - pc))

        def _eval_call(call: Call, t: int, scope: Optional[Dict[str, Any]], ctx_key: str) -> Any:
            fn = _expr_to_dotted(call.func) or ""
            cid = call.call_id

            # Short-circuit visual / alert / log declarations cleanly
            if fn in ("strategy", "indicator", "study", "plot", "hline", "fill", "bgcolor",
                      "barcolor", "plotcandle", "plotbar", "alert", "runtime.error") or fn.startswith(("table.", "line.", "box.", "log.")):
                if dry_run and fn == "plot" and call.args:
                    _eval_expr(call.args[0].value, t, scope, ctx_key)
                return NA

            # Strategy trade inspection functions (opentrades.* / closedtrades.*)
            if fn.startswith("strategy.opentrades."):
                attr = fn.split(".")[-1]
                idx_arg = int(pine_num(_eval_expr(call.args[0].value, t, scope, ctx_key), 0)) if call.args else 0
                if not open_legs or idx_arg < 0 or idx_arg >= len(open_legs):
                    return 0.0 if attr == "size" else NA
                lg = open_legs[idx_arg]
                if attr == "entry_price":
                    return lg["price"]
                if attr == "entry_bar_index":
                    return lg["bar"]
                if attr == "entry_id":
                    return lg.get("label", "L")
                if attr == "size":
                    return lg["qty"] if pos_size >= 0 else -lg["qty"]
                if attr == "profit":
                    return (closes[t] - lg["price"]) * lg["qty"] if pos_size >= 0 else (lg["price"] - closes[t]) * lg["qty"]
                return NA

            if fn.startswith("strategy.closedtrades."):
                attr = fn.split(".")[-1]
                idx_arg = int(pine_num(_eval_expr(call.args[0].value, t, scope, ctx_key), 0)) if call.args else 0
                if not closed_trades or idx_arg < 0 or idx_arg >= len(closed_trades):
                    return NA
                ct = closed_trades[idx_arg]
                if attr == "profit_percent":
                    return ct["net_pct"]
                if attr == "profit":
                    return ct["net_pnl"]
                if attr == "exit_bar_index":
                    return ct["exit_bar"]
                if attr == "entry_bar_index":
                    return ct["entry_bar"]
                if attr == "exit_comment":
                    return ct.get("exit_reason", "")
                if attr == "size":
                    return ct["quantity"] if ct["direction"] == "long" else -ct["quantity"]
                if attr == "exit_price":
                    return ct["exit_price"]
                if attr == "entry_price":
                    return ct["entry_price"]
                return NA

            # Label/shape signal hooks
            if fn in ("plotshape", "plotchar", "plotarrow", "label.new", "alertcondition"):
                lbl_meta = self._label_map.get(cid)
                if lbl_meta and (dry_run or t >= eval_start_idx):
                    cond_arg = call.args[0].value if fn != "label.new" and call.args else None
                    triggered = pine_bool(_eval_expr(cond_arg, t, scope, ctx_key)) if cond_arg is not None else True
                    if triggered and not dry_run:
                        bar_signals.append({
                            "bar_index": t,
                            "intent": lbl_meta["intent"],
                            "label": lbl_meta["label"],
                            "source": fn,
                        })
                        if signal_mode == "LABEL_PLOTSHAPE_SIGNALS":
                            if lbl_meta["intent"] == "BUY":
                                pending_orders.append({
                                    "kind": "ENTRY", "direction": "long", "id": lbl_meta["label"], "bar_t": t
                                })
                            elif lbl_meta["intent"] == "SELL":
                                if signal_direction_mode == "long_short":
                                    pending_orders.append({
                                        "kind": "ENTRY", "direction": "short", "id": lbl_meta["label"], "bar_t": t
                                    })
                                else:
                                    pending_orders.append({"kind": "CLOSE_ALL", "id": lbl_meta["label"], "bar_t": t})
                return NA

            # Strategy order commands
            if fn in ("strategy.entry", "strategy.order"):
                oid = str(_eval_expr(_extract_call_arg(call, 0, "id") or Literal(value="L"), t, scope, ctx_key))
                dir_arg = _eval_expr(_extract_call_arg(call, 1, "direction") or Literal(value="strategy.long"), t, scope, ctx_key)
                when_arg = _extract_call_arg(call, -1, "when")
                if when_arg is not None and not pine_bool(_eval_expr(when_arg, t, scope, ctx_key)):
                    return NA
                qty_arg = _extract_call_arg(call, 2, "qty")
                limit_arg = _extract_call_arg(call, 3, "limit")
                stop_arg = _extract_call_arg(call, 4, "stop")
                direction = "short" if str(dir_arg) == "strategy.short" else "long"
                custom_qty = pine_float(_eval_expr(qty_arg, t, scope, ctx_key)) if qty_arg else None
                if not dry_run:
                    pending_orders.append({
                        "kind": "ENTRY",
                        "direction": direction,
                        "id": oid,
                        "qty": custom_qty,
                        "limit": pine_float(_eval_expr(limit_arg, t, scope, ctx_key)) if limit_arg else None,
                        "stop": pine_float(_eval_expr(stop_arg, t, scope, ctx_key)) if stop_arg else None,
                        "bar_t": t,
                    })
                return NA

            if fn in ("strategy.close", "strategy.close_all"):
                oid = str(_eval_expr(_extract_call_arg(call, 0, "id") or Literal(value=""), t, scope, ctx_key))
                cmt_arg = _extract_call_arg(call, 1, "comment") if fn == "strategy.close" else _extract_call_arg(call, 0, "comment")
                cmt = str(_eval_expr(cmt_arg, t, scope, ctx_key)) if cmt_arg is not None else ""
                when_arg = _extract_call_arg(call, -1, "when")
                if when_arg is not None and not pine_bool(_eval_expr(when_arg, t, scope, ctx_key)):
                    return NA
                qp_arg = _extract_call_arg(call, -1, "qty_percent")
                qty_pct = pine_float(_eval_expr(qp_arg, t, scope, ctx_key)) if qp_arg is not None else 100.0
                if qty_pct is None or qty_pct <= 0:
                    qty_pct = 100.0
                target_dir = "long" if oid.lower() == "long" else ("short" if oid.lower() == "short" else None)
                if not dry_run:
                    pending_orders.append({
                        "kind": "CLOSE_ALL",
                        "id": cmt or oid or "EXIT",
                        "target_direction": target_dir,
                        "qty_percent": min(100.0, float(qty_pct)),
                        "bar_t": t,
                    })
                return NA

            if fn == "strategy.exit":
                when_arg = _extract_call_arg(call, -1, "when")
                if when_arg is not None and not pine_bool(_eval_expr(when_arg, t, scope, ctx_key)):
                    return NA
                profit_arg = _extract_call_arg(call, 2, "profit")
                limit_arg = _extract_call_arg(call, 3, "limit")
                loss_arg = _extract_call_arg(call, 4, "loss")
                stop_arg = _extract_call_arg(call, 5, "stop")
                nonlocal active_exit_rule
                active_exit_rule = {
                    "profit": pine_float(_eval_expr(profit_arg, t, scope, ctx_key)) if profit_arg else None,
                    "limit": pine_float(_eval_expr(limit_arg, t, scope, ctx_key)) if limit_arg else None,
                    "loss": pine_float(_eval_expr(loss_arg, t, scope, ctx_key)) if loss_arg else None,
                    "stop": pine_float(_eval_expr(stop_arg, t, scope, ctx_key)) if stop_arg else None,
                }
                return NA

            if fn in ("strategy.cancel", "strategy.cancel_all"):
                if not dry_run:
                    pending_orders.clear()
                return NA

            # Input calls
            if fn == "input" or fn.startswith("input."):
                # Handled primarily on assign, fallback evaluates arg 0
                if call.args:
                    return _eval_expr(_extract_call_arg(call, 0, "defval") or call.args[0].value, t, scope, ctx_key)
                return NA

            if fn == "timestamp":
                vals = [_eval_expr(a.value, t, scope, ctx_key) for a in call.args]
                if len(vals) == 1:
                    return _parse_timestamp_arg(vals[0])
                if len(vals) >= 3:
                    try:
                        y, m, d = int(vals[0]), int(vals[1]), int(vals[2])
                        hh = int(vals[3]) if len(vals) > 3 else 0
                        mm = int(vals[4]) if len(vals) > 4 else 0
                        ss = int(vals[5]) if len(vals) > 5 else 0
                        return datetime(y, m, d, hh, mm, ss, tzinfo=timezone.utc).timestamp() * 1000.0
                    except Exception:
                        return 0.0
                return 0.0

            # Core builtins
            if fn == "nz":
                val = _eval_expr(_extract_call_arg(call, 0, "source") or call.args[0].value, t, scope, ctx_key)
                rep = _eval_expr(_extract_call_arg(call, 1, "replacement"), t, scope, ctx_key) if len(call.args) > 1 else 0.0
                return rep if is_na(val) else val

            if fn == "na":
                return is_na(_eval_expr(call.args[0].value, t, scope, ctx_key)) if call.args else True

            if fn == "fixnan":
                st = _get_state(cid, ctx_key)
                val = _eval_expr(call.args[0].value, t, scope, ctx_key)
                if not is_na(val):
                    st["last"] = val
                    return val
                return st.get("last", NA)

            if fn == "iff":
                c = _eval_expr(call.args[0].value, t, scope, ctx_key)
                return _eval_expr(call.args[1].value, t, scope, ctx_key) if pine_bool(c) else _eval_expr(call.args[2].value, t, scope, ctx_key)

            if fn in ("color.new", "color.rgb"):
                return "color"
            if fn.startswith("str."):
                if fn == "str.tostring" and call.args:
                    v = _eval_expr(call.args[0].value, t, scope, ctx_key)
                    return "NaN" if is_na(v) else str(v)
                if fn == "str.contains" and len(call.args) >= 2:
                    s1 = str(_eval_expr(call.args[0].value, t, scope, ctx_key))
                    s2 = str(_eval_expr(call.args[1].value, t, scope, ctx_key))
                    return s2 in s1
                return ""

            # Math functions (v4 & v5/6)
            mfn = fn.replace("math.", "") if fn.startswith("math.") else fn
            if mfn in ("abs", "max", "min", "round", "sqrt", "pow", "log", "log10", "exp", "floor", "ceil", "sign", "avg", "sum"):
                args_eval = [_eval_expr(a.value, t, scope, ctx_key) for a in call.args]
                if mfn in ("max", "min", "avg", "sum"):
                    nums = [pine_float(x) for x in args_eval]
                    if any(x is None for x in nums):
                        return NA
                    if mfn == "max":
                        return max(nums)
                    if mfn == "min":
                        return min(nums)
                    if mfn == "avg":
                        return sum(nums) / len(nums)
                    return sum(nums)
                x0 = pine_float(args_eval[0]) if args_eval else None
                if x0 is None:
                    return NA
                if mfn == "abs":
                    return abs(x0)
                if mfn == "sqrt":
                    return math.sqrt(x0) if x0 >= 0 else NA
                if mfn == "log":
                    return math.log(x0) if x0 > 0 else NA
                if mfn == "log10":
                    return math.log10(x0) if x0 > 0 else NA
                if mfn == "exp":
                    return math.exp(min(x0, 700.0))
                if mfn == "floor":
                    return math.floor(x0)
                if mfn == "ceil":
                    return math.ceil(x0)
                if mfn == "sign":
                    return 1.0 if x0 > 0 else (-1.0 if x0 < 0 else 0.0)
                if mfn == "round":
                    prec = int(pine_num(args_eval[1], 0)) if len(args_eval) > 1 else 0
                    return round(x0, prec) if prec > 0 else float(round(x0))
                if mfn == "pow" and len(args_eval) >= 2:
                    p0 = pine_float(args_eval[1])
                    return (x0 ** p0) if p0 is not None else NA

            # TA functions (v4 alias + v5/6 ta.*)
            tfn = fn[3:] if fn.startswith("ta.") else fn
            st = _get_state(cid, ctx_key)

            if tfn == "sma":
                src = _eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key)
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 14)))
                return _ta_sma(st, src, ln)

            if tfn == "ema":
                src = _eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key)
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 14)))
                return _ta_ema(st, src, ln)

            if tfn == "rma":
                src = _eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key)
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 14)))
                return _ta_rma(st, src, ln)

            if tfn == "wma":
                src = _eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key)
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 14)))
                return _ta_wma(st, src, ln)

            if tfn == "vwma":
                src = pine_float(_eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key))
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 20)))
                pv = (src * volumes[t]) if src is not None else NA
                num_s = _ta_sma(st.setdefault("pv", {}), pv, ln)
                den_s = _ta_sma(st.setdefault("vv", {}), volumes[t], ln)
                nf, df = pine_float(num_s), pine_float(den_s)
                return (nf / df) if (nf is not None and df is not None and df != 0) else NA

            if tfn == "hma":
                src = pine_float(_eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key))
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 14)))
                w_half = _ta_wma(st.setdefault("w1", {}), src, max(1, ln // 2))
                w_full = _ta_wma(st.setdefault("w2", {}), src, ln)
                if is_na(w_half) or is_na(w_full):
                    return NA
                return _ta_wma(st.setdefault("w3", {}), 2.0 * w_half - w_full, max(1, int(round(math.sqrt(ln)))))

            if tfn == "tr":
                h_na = pine_bool(_eval_expr(call.args[0].value, t, scope, ctx_key)) if call.args else False
                return _ta_tr(t, h_na)

            if tfn == "atr":
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 0, "length"), t, scope, ctx_key), 14)))
                return _ta_rma(st, _ta_tr(t, True), ln)

            if tfn == "dmi":
                di_len = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 0, "diLength"), t, scope, ctx_key), 14)))
                adx_len = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "adxSmoothing"), t, scope, ctx_key), 14)))
                if t == 0:
                    plus_dm = NA
                    minus_dm = NA
                else:
                    up = highs[t] - highs[t - 1]
                    down = lows[t - 1] - lows[t]
                    plus_dm = up if (up > down and up > 0) else 0.0
                    minus_dm = down if (down > up and down > 0) else 0.0
                trur = _ta_rma(st.setdefault("tr", {}), _ta_tr(t, True), di_len)
                p_rma = _ta_rma(st.setdefault("pdm", {}), plus_dm, di_len)
                m_rma = _ta_rma(st.setdefault("mdm", {}), minus_dm, di_len)
                trf, pf, mf = pine_float(trur), pine_float(p_rma), pine_float(m_rma)
                if trf and trf != 0 and pf is not None and mf is not None:
                    plus = 100.0 * pf / trf
                    minus = 100.0 * mf / trf
                    st["last_p"] = plus
                    st["last_m"] = minus
                else:
                    plus = st.get("last_p", NA)
                    minus = st.get("last_m", NA)
                if is_na(plus) or is_na(minus):
                    dx = NA
                else:
                    s_di = plus + minus
                    dx = abs(plus - minus) / (1.0 if s_di == 0 else s_di) * 100.0
                adx = _ta_rma(st.setdefault("adx", {}), dx, adx_len)
                return [plus, minus, adx]

            if tfn == "rsi":
                src = pine_float(_eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key))
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 14)))
                prev_src = st.get("prev_src")
                st["prev_src"] = src
                if prev_src is None or src is None:
                    return NA
                chg = src - prev_src
                up = _ta_rma(st.setdefault("up", {}), max(chg, 0.0), ln)
                down = _ta_rma(st.setdefault("dn", {}), max(-chg, 0.0), ln)
                uf, df = pine_float(up), pine_float(down)
                if uf is None or df is None:
                    return NA
                if df == 0.0:
                    return 100.0
                if uf == 0.0:
                    return 0.0
                rs = uf / df
                return 100.0 - (100.0 / (1.0 + rs))

            if tfn == "macd":
                src = _eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key)
                fl = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "fastlen"), t, scope, ctx_key), 12)))
                sl = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 2, "slowlen"), t, scope, ctx_key), 26)))
                sigl = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 3, "siglen"), t, scope, ctx_key), 9)))
                ef = _ta_ema(st.setdefault("f", {}), src, fl)
                es = _ta_ema(st.setdefault("s", {}), src, sl)
                macd_l = (ef - es) if (not is_na(ef) and not is_na(es)) else NA
                sig_l = _ta_ema(st.setdefault("sig", {}), macd_l, sigl)
                hist_l = (macd_l - sig_l) if (not is_na(macd_l) and not is_na(sig_l)) else NA
                return [macd_l, sig_l, hist_l]

            if tfn in ("bb", "bbw"):
                src = _eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key)
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 20)))
                mult = pine_num(_eval_expr(_extract_call_arg(call, 2, "mult"), t, scope, ctx_key), 2.0)
                mid = _ta_sma(st.setdefault("m", {}), src, ln)
                sd = _ta_stdev(st.setdefault("sd", {}), src, ln)
                if is_na(mid) or is_na(sd):
                    return NA if tfn == "bbw" else [NA, NA, NA]
                up, lo = mid + mult * sd, mid - mult * sd
                return ((up - lo) / mid) if (tfn == "bbw" and mid != 0) else [mid, up, lo]

            if tfn == "kc":
                src = pine_float(_eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key))
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 20)))
                mult = pine_num(_eval_expr(_extract_call_arg(call, 2, "mult"), t, scope, ctx_key), 1.5)
                mid = _ta_ema(st.setdefault("m", {}), src, ln)
                rng = _ta_rma(st.setdefault("r", {}), _ta_tr(t, True), ln)
                if is_na(mid) or is_na(rng):
                    return [NA, NA, NA]
                return [mid, mid + mult * rng, mid - mult * rng]

            if tfn == "supertrend":
                factor = pine_num(_eval_expr(_extract_call_arg(call, 0, "factor"), t, scope, ctx_key), 3.0)
                atr_p = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "atrPeriod"), t, scope, ctx_key), 10)))
                atr_v = pine_float(_ta_rma(st.setdefault("atr", {}), _ta_tr(t, True), atr_p))
                if atr_v is None:
                    return [NA, NA]
                src_hl2 = hl2[t]
                ub = src_hl2 + factor * atr_v
                lb = src_hl2 - factor * atr_v
                pub = st.get("ub")
                plb = st.get("lb")
                if pub is not None and plb is not None:
                    pc = closes[t - 1]
                    lb = lb if (lb > plb or pc < plb) else plb
                    ub = ub if (ub < pub or pc > pub) else pub
                prev_st = st.get("st")
                if pub is None:
                    direction = 1
                elif prev_st == pub:
                    direction = -1 if closes[t] > ub else 1
                else:
                    direction = 1 if closes[t] < lb else -1
                st_val = lb if direction == -1 else ub
                st["ub"], st["lb"], st["st"], st["dir"] = ub, lb, st_val, direction
                return [st_val, float(direction)]

            if tfn == "stoch":
                src = pine_float(_eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key))
                hi = _eval_expr(_extract_call_arg(call, 1, "high"), t, scope, ctx_key)
                lo = _eval_expr(_extract_call_arg(call, 2, "low"), t, scope, ctx_key)
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 3, "length"), t, scope, ctx_key), 14)))
                hh = pine_float(_ta_highest(st.setdefault("hh", {}), hi, ln))
                ll = pine_float(_ta_lowest(st.setdefault("ll", {}), lo, ln))
                if src is None or hh is None or ll is None:
                    return NA
                return 100.0 * (src - ll) / (hh - ll) if (hh - ll) != 0 else 50.0

            if tfn == "cci":
                src = pine_float(_eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key))
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 20)))
                q = st.setdefault("q", deque())
                if src is None:
                    return NA
                q.append(src)
                if len(q) > ln:
                    q.popleft()
                if len(q) < ln:
                    return NA
                ma = sum(q) / ln
                dev = sum(abs(x - ma) for x in q) / ln
                return (src - ma) / (0.015 * dev) if dev != 0 else 0.0

            if tfn == "mfi":
                src = pine_float(_eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key))
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 14)))
                prev = st.get("prev")
                st["prev"] = src
                if prev is None or src is None:
                    return NA
                mf = src * volumes[t]
                up = _ta_sma(st.setdefault("up", {}), mf if src > prev else 0.0, ln)
                dn = _ta_sma(st.setdefault("dn", {}), mf if src < prev else 0.0, ln)
                uf, df = pine_float(up), pine_float(dn)
                if uf is None or df is None:
                    return NA
                return 100.0 if df == 0 else (100.0 - 100.0 / (1.0 + uf / df))

            if tfn == "stdev":
                src = _eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key)
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 20)))
                return _ta_stdev(st, src, ln)

            if tfn == "variance":
                sd = _ta_stdev(st, _eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key),
                                max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 20))))
                return (sd * sd) if not is_na(sd) else NA

            if tfn == "highest":
                src = _eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key) if len(call.args) >= 2 else highs[t]
                ln_arg = call.args[1].value if len(call.args) >= 2 else call.args[0].value
                ln = max(1, int(pine_num(_eval_expr(ln_arg, t, scope, ctx_key), 14)))
                return _ta_highest(st, src, ln)

            if tfn == "lowest":
                src = _eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key) if len(call.args) >= 2 else lows[t]
                ln_arg = call.args[1].value if len(call.args) >= 2 else call.args[0].value
                ln = max(1, int(pine_num(_eval_expr(ln_arg, t, scope, ctx_key), 14)))
                return _ta_lowest(st, src, ln)

            if tfn in ("crossover", "crossunder", "cross"):
                a = pine_float(_eval_expr(call.args[0].value, t, scope, ctx_key))
                b = pine_float(_eval_expr(call.args[1].value, t, scope, ctx_key))
                pa, pb = st.get("pa"), st.get("pb")
                st["pa"], st["pb"] = a, b
                if a is None or b is None or pa is None or pb is None:
                    return False
                if tfn == "crossover":
                    return (pa <= pb) and (a > b)
                if tfn == "crossunder":
                    return (pa >= pb) and (a < b)
                return ((pa <= pb) and (a > b)) or ((pa >= pb) and (a < b))

            if tfn in ("change", "mom", "roc"):
                src = pine_float(_eval_expr(call.args[0].value, t, scope, ctx_key))
                ln = max(1, int(pine_num(_eval_expr(call.args[1].value, t, scope, ctx_key), 1))) if len(call.args) > 1 else 1
                hist = st.setdefault("hist", [])
                hist.append(src)
                if len(hist) <= ln or src is None or hist[-1 - ln] is None:
                    return NA
                prev = hist[-1 - ln]
                if tfn == "roc":
                    return ((src - prev) / prev * 100.0) if prev != 0 else NA
                return src - prev

            if tfn in ("rising", "falling"):
                src = pine_float(_eval_expr(call.args[0].value, t, scope, ctx_key))
                ln = max(1, int(pine_num(_eval_expr(call.args[1].value, t, scope, ctx_key), 1)))
                q = st.setdefault("q", deque())
                q.append(src)
                if len(q) > ln + 1:
                    q.popleft()
                if len(q) < ln + 1 or any(x is None for x in q):
                    return False
                cur_v = q[-1]
                return all(cur_v > prev_v for prev_v in list(q)[:-1]) if tfn == "rising" else all(cur_v < prev_v for prev_v in list(q)[:-1])

            if tfn == "barssince":
                cond = pine_bool(_eval_expr(call.args[0].value, t, scope, ctx_key))
                if cond:
                    st["bs"] = 0
                    return 0
                prev_bs = st.get("bs")
                if prev_bs is None:
                    return NA
                st["bs"] = prev_bs + 1
                return prev_bs + 1

            if tfn == "valuewhen":
                cond = pine_bool(_eval_expr(call.args[0].value, t, scope, ctx_key))
                src = _eval_expr(call.args[1].value, t, scope, ctx_key)
                occ = max(0, int(pine_num(_eval_expr(call.args[2].value, t, scope, ctx_key), 0))) if len(call.args) > 2 else 0
                vals = st.setdefault("vals", [])
                if cond:
                    vals.append(src)
                return vals[-1 - occ] if occ < len(vals) else NA

            if tfn == "cum":
                src = pine_float(_eval_expr(call.args[0].value, t, scope, ctx_key))
                acc = st.get("acc", 0.0) + (src or 0.0)
                st["acc"] = acc
                return acc

            if fn == "ta.obv" or fn == "obv":
                acc = st.get("acc", 0.0)
                if t > 0:
                    if closes[t] > closes[t - 1]:
                        acc += volumes[t]
                    elif closes[t] < closes[t - 1]:
                        acc -= volumes[t]
                st["acc"] = acc
                return acc

            if fn == "ta.vwap" or fn == "vwap":
                num = st.get("num", 0.0) + hlc3[t] * max(volumes[t], 1.0)
                den = st.get("den", 0.0) + max(volumes[t], 1.0)
                st["num"], st["den"] = num, den
                return num / den if den > 0 else hlc3[t]

            if tfn in ("pivothigh", "pivotlow"):
                is_hi = (tfn == "pivothigh")
                if len(call.args) >= 3:
                    src = pine_float(_eval_expr(call.args[0].value, t, scope, ctx_key))
                    lb = max(1, int(pine_num(_eval_expr(call.args[1].value, t, scope, ctx_key), 2)))
                    rb = max(1, int(pine_num(_eval_expr(call.args[2].value, t, scope, ctx_key), 2)))
                else:
                    src = highs[t] if is_hi else lows[t]
                    lb = max(1, int(pine_num(_eval_expr(call.args[0].value, t, scope, ctx_key), 2))) if len(call.args) > 0 else 2
                    rb = max(1, int(pine_num(_eval_expr(call.args[1].value, t, scope, ctx_key), 2))) if len(call.args) > 1 else lb
                q = st.setdefault("q", deque())
                q.append(src)
                win_len = lb + rb + 1
                if len(q) > win_len:
                    q.popleft()
                if len(q) < win_len or any(x is None for x in q):
                    return NA
                arr_q = list(q)
                piv = arr_q[lb]
                if is_hi:
                    ok = all(piv > arr_q[k] for k in range(lb)) and all(piv >= arr_q[k] for k in range(lb + 1, win_len))
                else:
                    ok = all(piv < arr_q[k] for k in range(lb)) and all(piv <= arr_q[k] for k in range(lb + 1, win_len))
                return piv if ok else NA

            if fn == "ta.sar" or fn == "sar":
                start_af = pine_num(_eval_expr(call.args[0].value, t, scope, ctx_key), 0.02) if len(call.args) > 0 else 0.02
                inc_af = pine_num(_eval_expr(call.args[1].value, t, scope, ctx_key), 0.02) if len(call.args) > 1 else 0.02
                max_af = pine_num(_eval_expr(call.args[2].value, t, scope, ctx_key), 0.2) if len(call.args) > 2 else 0.2
                if "sar" not in st:
                    st["bull"] = True
                    st["sar"] = lows[t]
                    st["ep"] = highs[t]
                    st["af"] = start_af
                    return st["sar"]
                sar_v = st["sar"] + st["af"] * (st["ep"] - st["sar"])
                if st["bull"]:
                    if lows[t] < sar_v:
                        st["bull"] = False
                        sar_v = st["ep"]
                        st["ep"] = lows[t]
                        st["af"] = start_af
                    else:
                        if highs[t] > st["ep"]:
                            st["ep"] = highs[t]
                            st["af"] = min(max_af, st["af"] + inc_af)
                else:
                    if highs[t] > sar_v:
                        st["bull"] = True
                        sar_v = st["ep"]
                        st["ep"] = highs[t]
                        st["af"] = start_af
                    else:
                        if lows[t] < st["ep"]:
                            st["ep"] = lows[t]
                            st["af"] = min(max_af, st["af"] + inc_af)
                st["sar"] = sar_v
                return sar_v

            if fn == "timeframe.change":
                tf_arg = str(_eval_expr(call.args[0].value, t, scope, ctx_key)).upper() if call.args else "D"
                if t == 0:
                    return True
                if tf_arg in ("W", "1W"):
                    d0 = datetime.fromtimestamp(times_ms[t - 1] / 1000.0, tz=timezone.utc).isocalendar()[:2]
                    d1 = datetime.fromtimestamp(times_ms[t] / 1000.0, tz=timezone.utc).isocalendar()[:2]
                    return d0 != d1
                if tf_arg in ("M", "1M"):
                    d0 = datetime.fromtimestamp(times_ms[t - 1] / 1000.0, tz=timezone.utc)
                    d1 = datetime.fromtimestamp(times_ms[t] / 1000.0, tz=timezone.utc)
                    return (d0.year, d0.month) != (d1.year, d1.month)
                return True

            if fn == "request.security":
                # Same-symbol security passthrough for expression compatibility
                if len(call.args) >= 3:
                    return _eval_expr(call.args[2].value, t, scope, ctx_key)
                return NA

            # UDT Struct constructor: MyType.new(...)
            if fn.endswith(".new"):
                udt_name = fn[:-4]
                if udt_name in self._udt_defs:
                    udef = self._udt_defs[udt_name]
                    inst: Dict[str, Any] = {}
                    for idx_f, f_assign in enumerate(udef.fields):
                        fname_f = f_assign.targets[0]
                        ov = _extract_call_arg(call, idx_f, fname_f)
                        inst[fname_f] = _eval_expr(ov if ov is not None else f_assign.expr, t, scope, ctx_key)
                    return inst

            if tfn == "percentrank":
                src = pine_float(_eval_expr(_extract_call_arg(call, 0, "source"), t, scope, ctx_key))
                ln = max(1, int(pine_num(_eval_expr(_extract_call_arg(call, 1, "length"), t, scope, ctx_key), 20)))
                q = st.setdefault("q", deque())
                q.append(src)
                if len(q) > ln:
                    q.popleft()
                if src is None or len(q) < ln:
                    return NA
                valid = [x for x in q if x is not None]
                return (sum(1 for x in valid if x <= src) / len(valid) * 100.0) if valid else NA

            # User-defined Pine function
            if fn in self._func_defs:
                fdef = self._func_defs[fn]
                local_scope: Dict[str, Any] = {}
                for idx_p, (pname, pdef) in enumerate(fdef.params):
                    arg_ex = _extract_call_arg(call, idx_p, pname)
                    if arg_ex is not None:
                        local_scope[pname] = _eval_expr(arg_ex, t, scope, ctx_key)
                    elif pdef is not None:
                        local_scope[pname] = _eval_expr(pdef, t, scope, ctx_key)
                    else:
                        local_scope[pname] = NA
                return _exec_block_value(fdef.body, t, local_scope, f"{ctx_key}:{cid}")

            raise PineValidationError(
                f"Unsupported TradingView function '{fn}()' on line {call.line}.",
                line=call.line,
            )

        def _eval_expr(expr: Expr, t: int, scope: Optional[Dict[str, Any]], ctx_key: str) -> Any:
            if isinstance(expr, Literal):
                return expr.value

            if isinstance(expr, Ident):
                return _lookup_var(expr.name, t, scope)

            if isinstance(expr, Member):
                dotted = _expr_to_dotted(expr)
                if dotted:
                    if dotted == "strategy.position_size":
                        return pos_size
                    if dotted == "strategy.position_avg_price":
                        return pos_avg_px if pos_size != 0 else NA
                    if dotted == "strategy.opentrades":
                        return len(open_legs)
                    if dotted == "strategy.closedtrades":
                        return len(closed_trades)
                    if dotted == "strategy.initial_capital":
                        return init_cap
                    if dotted == "strategy.netprofit":
                        return round(sum(c["net_pnl"] for c in closed_trades), 2)
                    if dotted == "strategy.grossprofit":
                        return round(sum(c["net_pnl"] for c in closed_trades if c["net_pnl"] > 0), 2)
                    if dotted == "strategy.grossloss":
                        return round(abs(sum(c["net_pnl"] for c in closed_trades if c["net_pnl"] < 0)), 2)
                    if dotted == "strategy.equity":
                        unreal = (closes[t] - pos_avg_px) * pos_size if pos_size != 0 else 0.0
                        return cash + abs(pos_size) * pos_avg_px + unreal
                    if dotted in ("syminfo.ticker", "syminfo.tickerid", "syminfo.root"):
                        return symbol or "NSE"
                    if dotted == "syminfo.pointvalue":
                        return 1.0
                    if dotted == "syminfo.mintick":
                        return 0.05
                    if dotted in ("timeframe.period", "timeframe.main_period"):
                        return "D"
                    if dotted in _BUILTIN_CONSTANTS or dotted.startswith((
                        "color.", "shape.", "location.", "size.", "hline.", "display.",
                        "strategy.", "dayofweek.", "xloc.", "yloc.", "label.",
                        "plot.", "barmerge.", "chart.", "alert.", "scale.", "format.",
                        "currency.", "session.", "adjustment.", "extend.", "line.", "table.", "box.",
                        "position.", "text.", "barstate.",
                    )):
                        return _BUILTIN_CONSTANTS.get(dotted, dotted)
                    if dotted == "ta.tr":
                        return _ta_tr(t, False)
                obj_v = _eval_expr(expr.obj, t, scope, ctx_key)
                if isinstance(obj_v, dict) and expr.attr in obj_v:
                    return obj_v[expr.attr]
                return NA

            if isinstance(expr, Subscript):
                off = int(pine_num(_eval_expr(expr.index, t, scope, ctx_key), 0))
                target_t = t - off
                if target_t < 0:
                    return NA
                if isinstance(expr.obj, Ident):
                    name = expr.obj.name
                    b = _get_builtin_series(name, t, off)
                    if b is not None:
                        return b
                    arr = series_store.get(name)
                    if arr is not None:
                        return arr[target_t]
                    raise PineValidationError(f"Undefined series '{name}[{off}]' on line {expr.line}.", line=expr.line)
                return _eval_expr(expr.obj, target_t, scope, ctx_key) if off == 0 else NA

            if isinstance(expr, TupleExpr):
                return [_eval_expr(it, t, scope, ctx_key) for it in expr.items]

            if isinstance(expr, UnaryOp):
                v = _eval_expr(expr.operand, t, scope, ctx_key)
                if expr.op == "not":
                    return not pine_bool(v)
                f = pine_float(v)
                if f is None:
                    return NA
                return -f if expr.op == "-" else f

            if isinstance(expr, BinOp):
                if expr.op == "and":
                    lv = _eval_expr(expr.left, t, scope, ctx_key)
                    if not pine_bool(lv):
                        return False
                    return pine_bool(_eval_expr(expr.right, t, scope, ctx_key))
                if expr.op == "or":
                    lv = _eval_expr(expr.left, t, scope, ctx_key)
                    if pine_bool(lv):
                        return True
                    return pine_bool(_eval_expr(expr.right, t, scope, ctx_key))

                lv = _eval_expr(expr.left, t, scope, ctx_key)
                rv = _eval_expr(expr.right, t, scope, ctx_key)
                op = expr.op

                if op == "==":
                    if is_na(lv) or is_na(rv):
                        return False
                    return lv == rv
                if op == "!=":
                    if is_na(lv) or is_na(rv):
                        return False
                    return lv != rv
                if op == "+" and (isinstance(lv, str) or isinstance(rv, str)):
                    return str(lv) + str(rv)

                lf, rf = pine_float(lv), pine_float(rv)
                if lf is None or rf is None:
                    return False if op in ("<", "<=", ">", ">=") else NA
                if op == "<":
                    return lf < rf
                if op == "<=":
                    return lf <= rf
                if op == ">":
                    return lf > rf
                if op == ">=":
                    return lf >= rf
                if op == "+":
                    return lf + rf
                if op == "-":
                    return lf - rf
                if op == "*":
                    return lf * rf
                if op == "/":
                    return (lf / rf) if rf != 0.0 else NA
                if op == "%":
                    return (lf % rf) if rf != 0.0 else NA

            if isinstance(expr, Ternary):
                c = _eval_expr(expr.cond, t, scope, ctx_key)
                return _eval_expr(expr.true_expr, t, scope, ctx_key) if pine_bool(c) else _eval_expr(expr.false_expr, t, scope, ctx_key)

            if isinstance(expr, Call):
                return _eval_call(expr, t, scope, ctx_key)

            if isinstance(expr, IfExpr):
                for br_c, br_b in expr.branches:
                    if pine_bool(_eval_expr(br_c, t, scope, ctx_key)):
                        return _exec_block_value(br_b, t, scope, ctx_key)
                if expr.else_body:
                    return _exec_block_value(expr.else_body, t, scope, ctx_key)
                return NA

            return NA

        def _exec_stmt(st: Stmt, t: int, scope: Optional[Dict[str, Any]], ctx_key: str) -> Any:
            if isinstance(st, (FuncDefStmt, TypeDefStmt)):
                return NA

            if isinstance(st, FieldAssignStmt):
                obj_v = _lookup_var(st.obj_name, t, scope)
                if isinstance(obj_v, dict):
                    val = _eval_expr(st.expr, t, scope, ctx_key)
                    if st.op in ("+=", "-=", "*=", "/=", "%="):
                        cv = pine_float(obj_v.get(st.attr_name))
                        rv = pine_float(val)
                        if cv is not None and rv is not None:
                            val = cv + rv if st.op == "+=" else cv - rv if st.op == "-=" else cv * rv if st.op == "*=" else (cv / rv if rv != 0 else NA)
                        else:
                            val = NA
                    obj_v[st.attr_name] = val
                    return val
                return NA

            if isinstance(st, ControlFlowStmt):
                raise _BreakSignal() if st.kind == "break" else _ContinueSignal()

            if isinstance(st, AssignStmt):
                if st.is_var and t > 0 and not st.is_tuple:
                    tgt0 = st.targets[0]
                    if tgt0 in persisted_vars and st.op == "=":
                        # Carry forward previous bar's var value
                        prev_val = series_store[tgt0][t - 1]
                        _record_var(tgt0, prev_val, t, scope)
                        return prev_val

                # Check UI input overrides on top-level input assignment
                if scope is None and len(st.targets) == 1 and st.targets[0] in self.input_overrides:
                    val = self.input_overrides[st.targets[0]]
                else:
                    val = _eval_expr(st.expr, t, scope, ctx_key)

                if st.is_tuple:
                    seq = val if isinstance(val, (list, tuple)) else [NA] * len(st.targets)
                    for idx_t, tgt in enumerate(st.targets):
                        item_v = seq[idx_t] if idx_t < len(seq) else NA
                        _record_var(tgt, item_v, t, scope)
                    return seq

                tgt = st.targets[0]
                if st.is_var:
                    persisted_vars.add(tgt)
                if st.op in ("+=", "-=", "*=", "/=", "%="):
                    cur_v = pine_float(_lookup_var(tgt, t, scope))
                    rhs_v = pine_float(val)
                    if cur_v is None or rhs_v is None:
                        val = NA
                    elif st.op == "+=":
                        val = cur_v + rhs_v
                    elif st.op == "-=":
                        val = cur_v - rhs_v
                    elif st.op == "*=":
                        val = cur_v * rhs_v
                    elif st.op == "/":
                        val = (cur_v / rhs_v) if rhs_v != 0 else NA
                    elif st.op == "%=":
                        val = (cur_v % rhs_v) if rhs_v != 0 else NA
                _record_var(tgt, val, t, scope, is_rebind=(st.op != "=" and tgt in series_store))
                return val

            if isinstance(st, IfStmt):
                for br_c, br_b in st.branches:
                    if pine_bool(_eval_expr(br_c, t, scope, ctx_key)):
                        return _exec_block_value(br_b, t, scope, ctx_key)
                if st.else_body:
                    return _exec_block_value(st.else_body, t, scope, ctx_key)
                return NA

            if isinstance(st, ForStmt):
                s_i = int(pine_num(_eval_expr(st.start_expr, t, scope, ctx_key), 0))
                e_i = int(pine_num(_eval_expr(st.end_expr, t, scope, ctx_key), 0))
                step_i = int(pine_num(_eval_expr(st.step_expr, t, scope, ctx_key), 1 if e_i >= s_i else -1)) if st.step_expr else (1 if e_i >= s_i else -1)
                if step_i == 0:
                    step_i = 1
                loop_scope = dict(scope or {})
                last_v = NA
                cur_i = s_i
                guard = 0
                while ((cur_i <= e_i) if step_i > 0 else (cur_i >= e_i)) and guard < 2000:
                    guard += 1
                    loop_scope[st.var_name] = cur_i
                    try:
                        last_v = _exec_block_value(st.body, t, loop_scope, ctx_key)
                    except _BreakSignal:
                        break
                    except _ContinueSignal:
                        pass
                    cur_i += step_i
                if scope is not None:
                    scope.update({k: v for k, v in loop_scope.items() if k in scope})
                return last_v

            if isinstance(st, SwitchStmt):
                subj_v = _eval_expr(st.subject, t, scope, ctx_key) if st.subject else None
                for case_ex, case_body in st.cases:
                    if case_ex is None:
                        return _exec_block_value(case_body, t, scope, ctx_key)
                    cv = _eval_expr(case_ex, t, scope, ctx_key)
                    matched = (subj_v == cv) if st.subject is not None else pine_bool(cv)
                    if matched:
                        return _exec_block_value(case_body, t, scope, ctx_key)
                return NA

            if isinstance(st, ExprStmt):
                return _eval_expr(st.expr, t, scope, ctx_key)

            return NA

        def _exec_block_value(st_list: List[Stmt], t: int, scope: Optional[Dict[str, Any]], ctx_key: str) -> Any:
            last_v = NA
            for st in st_list:
                last_v = _exec_stmt(st, t, scope, ctx_key)
            return last_v

        def _close_position(exit_t: int, exit_px: float, reason: str, qty_percent: float = 100.0) -> None:
            nonlocal cash, pos_size, pos_avg_px, active_exit_rule
            if pos_size == 0.0 or not open_legs:
                return
            frac = min(1.0, max(0.01, float(qty_percent) / 100.0))
            direction = "long" if pos_size > 0 else "short"
            abs_qty_full = abs(pos_size)
            close_qty = abs_qty_full * frac
            fill_px = max(0.01, exit_px - slip_pts) if direction == "long" else (exit_px + slip_pts)
            exit_comm = close_qty * fill_px * (comm_pct / 100.0)
            bar_events.append({
                "bar_index": exit_t, "kind": "CLOSE", "direction": direction,
                "price": round(fill_px, 2), "label": reason, "qty_percent": round(frac * 100.0, 2),
            })
            entry_cost_full = sum(lg["cost"] for lg in open_legs)
            entry_comm_full = sum(lg["commission"] for lg in open_legs)
            entry_cost = entry_cost_full * frac
            entry_comm = entry_comm_full * frac
            if direction == "long":
                gross_pnl = (fill_px - pos_avg_px) * close_qty
                cash += (close_qty * fill_px - exit_comm)
            else:
                gross_pnl = (pos_avg_px - fill_px) * close_qty
                cash += (entry_cost + gross_pnl - exit_comm)

            net_pnl = gross_pnl - entry_comm - exit_comm
            net_pct = (net_pnl / entry_cost * 100.0) if entry_cost > 0 else 0.0
            gross_pct = (gross_pnl / entry_cost * 100.0) if entry_cost > 0 else 0.0
            closed_trades.append({
                "symbol": symbol,
                "direction": direction,
                "entry_bar": open_legs[0]["bar"],
                "exit_bar": exit_t,
                "holding_bars": max(1, exit_t - open_legs[0]["bar"]),
                "entry_price": round(pos_avg_px, 2),
                "exit_price": round(fill_px, 2),
                "legs": len(open_legs),
                "signal_label": open_legs[0].get("label", "BUY"),
                "quantity": round(close_qty, 4),
                "capital_invested": round(entry_cost, 2),
                "gross_pnl": round(gross_pnl, 2),
                "net_pnl": round(net_pnl, 2),
                "gross_pct": round(gross_pct, 2),
                "net_pct": round(net_pct, 2),
                "exit_reason": reason,
            })
            if frac >= 0.999:
                pos_size = 0.0
                pos_avg_px = 0.0
                open_legs.clear()
                active_exit_rule = None
            else:
                rem = 1.0 - frac
                pos_size = (abs_qty_full * rem) if direction == "long" else -(abs_qty_full * rem)
                for lg in open_legs:
                    lg["qty"] *= rem
                    lg["cost"] *= rem
                    lg["commission"] *= rem

        def _fill_orders(fill_t: int, fill_px_base: float) -> None:
            nonlocal cash, pos_size, pos_avg_px
            if not pending_orders:
                return
            orders_now = list(pending_orders)
            pending_orders.clear()

            for od in orders_now:
                if od["kind"] == "CLOSE_ALL":
                    if pos_size != 0.0:
                        t_dir = od.get("target_direction")
                        cur_dir = "long" if pos_size > 0 else "short"
                        if t_dir and t_dir != cur_dir:
                            continue
                        _close_position(fill_t, fill_px_base, od.get("id", "EXIT"), qty_percent=od.get("qty_percent", 100.0))
                    continue

                if od["kind"] == "ENTRY":
                    d = od["direction"]
                    # If opposite direction open -> close & flip
                    if (d == "long" and pos_size < 0) or (d == "short" and pos_size > 0):
                        _close_position(fill_t, fill_px_base, f"FLIP_{d.upper()}")
                    if len(open_legs) >= pyramiding:
                        continue
                    fill_px = (fill_px_base + slip_pts) if d == "long" else max(0.01, fill_px_base - slip_pts)
                    if od.get("qty") and od["qty"] > 0:
                        alloc = min(cash * 0.99, od["qty"] * fill_px)
                    elif qty_type == "strategy.cash":
                        alloc = min(cash * 0.99, qty_val)
                    elif qty_type == "strategy.fixed":
                        alloc = min(cash * 0.99, qty_val * fill_px)
                    else:
                        eq_now = cash + (abs(pos_size) * fill_px_base if pos_size != 0 else 0.0)
                        alloc = min(cash / (1.0 + comm_pct / 100.0), eq_now * (qty_val / 100.0))
                    if alloc <= 1.0 or fill_px <= 0.0:
                        continue
                    qty = alloc / fill_px
                    comm = alloc * (comm_pct / 100.0)
                    if cash < alloc + comm:
                        alloc = cash / (1.0 + comm_pct / 100.0)
                        qty = alloc / fill_px
                        comm = alloc * (comm_pct / 100.0)
                    cash -= (alloc + comm)
                    prev_abs = abs(pos_size)
                    new_abs = prev_abs + qty
                    pos_avg_px = ((pos_avg_px * prev_abs) + (fill_px * qty)) / new_abs
                    pos_size = new_abs if d == "long" else -new_abs
                    open_legs.append({
                        "bar": fill_t,
                        "price": fill_px,
                        "qty": qty,
                        "cost": alloc,
                        "commission": comm,
                        "label": od.get("visual_label") or od.get("id", d.upper()),
                    })
                    bar_events.append({
                        "bar_index": fill_t, "kind": "ENTRY", "direction": d,
                        "price": round(fill_px, 2), "label": od.get("visual_label") or od.get("id", d.upper()),
                        "leg_index": len(open_legs),
                    })

        # Fallback boolean signal variable detection state
        prev_var_buy = False
        prev_var_sell = False

        # Carry forward persisted `var` storage cleanly bar by bar
        for t in range(n):
            # 1. Execute queued next-bar open orders (when process_orders_on_close == False)
            if not dry_run and not process_on_close and t >= eval_start_idx:
                _fill_orders(t, opens[t])

            # 2. Check active strategy.exit stop / limit against bar high/low
            if not dry_run and active_exit_rule and pos_size != 0.0 and t >= eval_start_idx:
                sl = active_exit_rule.get("stop")
                tp = active_exit_rule.get("limit")
                if sl is None and active_exit_rule.get("loss"):
                    sl = pos_avg_px - active_exit_rule["loss"] * 0.05 if pos_size > 0 else pos_avg_px + active_exit_rule["loss"] * 0.05
                if tp is None and active_exit_rule.get("profit"):
                    tp = pos_avg_px + active_exit_rule["profit"] * 0.05 if pos_size > 0 else pos_avg_px - active_exit_rule["profit"] * 0.05
                if pos_size > 0:
                    if sl is not None and lows[t] <= sl:
                        _close_position(t, min(opens[t], sl), "STOP_LOSS")
                    elif tp is not None and highs[t] >= tp:
                        _close_position(t, max(opens[t], tp), "TAKE_PROFIT")
                elif pos_size < 0:
                    if sl is not None and highs[t] >= sl:
                        _close_position(t, max(opens[t], sl), "STOP_LOSS")
                    elif tp is not None and lows[t] <= tp:
                        _close_position(t, min(opens[t], tp), "TAKE_PROFIT")

            # Ensure all persistent `var` names carry forward previous bar value BEFORE execution in case an `if` branch is skipped
            if t > 0:
                for pvar in persisted_vars:
                    if pvar in series_store:
                        series_store[pvar][t] = series_store[pvar][t - 1]

            # 3. Evaluate all statements on bar t
            for st in self.stmts:
                _exec_stmt(st, t, None, "main")

            # If using fallback boolean signal variables (neither strategy.entry nor labeled plotshape)
            if signal_mode == "BOOLEAN_SIGNAL_VARS" and t >= eval_start_idx and not dry_run:
                b_trig = any(
                    pine_bool(series_store[v["name"]][t])
                    for v in self.meta_info["signal_vars"]
                    if v["intent"] == "BUY" and v["name"] in series_store
                )
                s_trig = any(
                    pine_bool(series_store[v["name"]][t])
                    for v in self.meta_info["signal_vars"]
                    if v["intent"] == "SELL" and v["name"] in series_store
                )
                if b_trig and not prev_var_buy:
                    bar_signals.append({"bar_index": t, "intent": "BUY", "label": "BUY", "source": "boolean_var"})
                    pending_orders.append({"kind": "ENTRY", "direction": "long", "id": "BUY", "bar_t": t})
                if s_trig and not prev_var_sell:
                    bar_signals.append({"bar_index": t, "intent": "SELL", "label": "SELL", "source": "boolean_var"})
                    pending_orders.append({"kind": "CLOSE_ALL", "id": "SELL", "bar_t": t})
                prev_var_buy, prev_var_sell = b_trig, s_trig

            # Prevent pre-window warmup signals from opening positions before window start
            if t < eval_start_idx and not dry_run:
                pending_orders.clear()
            elif not dry_run and pending_orders and bar_signals:
                # Attach matching plotshape/label text from this bar onto queued orders for readable audit logs
                today_buy_lbl = next((s["label"] for s in bar_signals if s["bar_index"] == t and s["intent"] == "BUY"), None)
                today_sell_lbl = next((s["label"] for s in bar_signals if s["bar_index"] == t and s["intent"] == "SELL"), None)
                for od in pending_orders:
                    if od.get("bar_t") == t:
                        if od["kind"] == "ENTRY" and today_buy_lbl and od.get("direction") == "long":
                            od["visual_label"] = today_buy_lbl
                        elif od["kind"] == "CLOSE_ALL" and today_sell_lbl:
                            od["visual_label"] = today_sell_lbl
                            od["id"] = today_sell_lbl

            # 4. Fill same-bar close orders if process_orders_on_close == True
            if not dry_run and process_on_close and t >= eval_start_idx:
                _fill_orders(t, closes[t])

        # Open position mark-to-market at end of window
        open_pos = None
        if not dry_run and pos_size != 0.0 and open_legs:
            direction = "long" if pos_size > 0 else "short"
            unreal = (closes[-1] - pos_avg_px) * pos_size
            entry_cost = sum(lg["cost"] for lg in open_legs)
            open_pos = {
                "symbol": symbol,
                "direction": direction,
                "entry_bar": open_legs[0]["bar"],
                "entry_price": round(pos_avg_px, 2),
                "current_price": round(closes[-1], 2),
                "legs": len(open_legs),
                "unrealized_pnl": round(unreal, 2),
                "unrealized_pct": round((unreal / entry_cost * 100.0), 2) if entry_cost > 0 else 0.0,
            }

        return {
            "trades": closed_trades,
            "signals": bar_signals,
            "bar_events": bar_events,
            "pending_next_bar": pending_orders,
            "open_position": open_pos,
        }


_BUILTIN_CONSTANTS: Dict[str, Any] = {
    "strategy.long": "strategy.long",
    "strategy.short": "strategy.short",
    "strategy.percent_of_equity": "strategy.percent_of_equity",
    "strategy.cash": "strategy.cash",
    "strategy.fixed": "strategy.fixed",
    "strategy.commission.percent": "strategy.commission.percent",
    "strategy.commission.cash_per_contract": "strategy.commission.cash_per_contract",
    "strategy.commission.cash_per_order": "strategy.commission.cash_per_order",
    "dayofweek.sunday": 1, "dayofweek.monday": 2, "dayofweek.tuesday": 3,
    "dayofweek.wednesday": 4, "dayofweek.thursday": 5, "dayofweek.friday": 6, "dayofweek.saturday": 7,
    "timeframe.isdaily": True, "timeframe.isintraday": False, "timeframe.isweekly": False,
    "barstate.isconfirmed": True, "barstate.islast": False, "barstate.ishistory": True,
    "currency.INR": "INR", "currency.USD": "USD", "currency.NONE": "NONE",
}


# ---------------------------------------------------------------------------
# Public Compile & Validate API
# ---------------------------------------------------------------------------

def compile_and_validate_pine(
    source: str,
    input_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[PineVM, Dict[str, Any]]:
    """
    Fully tokenizes, parses, checks structural completeness, classifies BUY/SELL signals,
    and executes a 120-bar dry-run compilation check to catch any runtime errors upfront.
    Raises PineValidationError with line-level diagnostics on any issue.
    """
    tokens, meta = preprocess_and_tokenize(source)
    parser = PineParser(tokens, meta["raw_lines"])
    stmts = parser.parse_program()
    if not stmts:
        raise PineValidationError("Script contains no executable Pine statements.", line=1)

    inspection = inspect_pine_ast(stmts, meta)
    vm = PineVM(stmts, inspection, input_overrides=input_overrides)

    # 120-bar dry-run sanity execution so undefined vars / unsupported funcs fail fast
    n_dry = 120
    base_ts = datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1000.0
    dry_opens = [100.0 + math.sin(i * 0.15) * 5.0 for i in range(n_dry)]
    dry_highs = [o + 2.5 for o in dry_opens]
    dry_lows = [o - 2.0 for o in dry_opens]
    dry_closes = [o + math.cos(i * 0.2) * 1.5 for i, o in enumerate(dry_opens)]
    dry_vols = [100000.0 + (i % 7) * 15000.0 for i in range(n_dry)]
    dry_times = [base_ts + i * 86400000.0 for i in range(n_dry)]
    vm.run_on_bars(dry_opens, dry_highs, dry_lows, dry_closes, dry_vols, dry_times, eval_start_idx=50, dry_run=True)

    return vm, inspection
