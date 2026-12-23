# https://quantpedia.com/strategies/sector-momentum-rotational-system/
#
# Use ten sector ETFs. Pick 3 ETFs with the strongest 12-month momentum into your portfolio and weight them equally. Hold them for one month and then rebalance.

#region imports
from AlgorithmImports import *
#endregion

class SectorMomentumAlgorithm(QCAlgorithm):

    _leverage: int = 5
    _roc_period: int = 12 * 21
    _selected_symbol_count: int = 3 # long symbol count

    def initialize(self) -> None:
        self.set_start_date(2000, 1, 1)  
        self.set_cash(100_000) 
        
        # daily ROC data
        self.data: Dict[str, RateOfChange] = {}
        
        self.set_warm_up(self._roc_period, Resolution.DAILY)

        self.long_universe: List[str] = [
            "VNQ",  # Vanguard Real Estate Index Fund
            "XLK",  # Technology Select Sector SPDR Fund
            "XLE",  # Energy Select Sector SPDR Fund
            "XLV",  # Health Care Select Sector SPDR Fund
            "XLF",  # Financial Select Sector SPDR Fund
            "XLI",  # Industrials Select Sector SPDR Fund
            "XLB",  # Materials Select Sector SPDR Fund
            "XLY",  # Consumer Discretionary Select Sector SPDR Fund
            "XLP",  # Consumer Staples Select Sector SPDR Fund
            "XLU"   # Utilities Select Sector SPDR Fund
        ]

        for ticker in self.long_universe:
            data = self.add_equity(ticker, Resolution.DAILY)
            data.set_leverage(self._leverage)
            
            self.data[ticker] = self.roc(ticker, self._roc_period, Resolution.DAILY)
        
        self.data[self.long_universe[0]].updated += self._on_roc_updated
        self._recent_month: int = -1
        self._rebalance_flag: bool = False

    def _on_roc_updated(self, sender, updated) -> None:
        # set rebalance flag
        if self._recent_month != self.time.month:
            self._recent_month = self.time.month
            self._rebalance_flag = True
        
    def OnData(self, data: Slice) -> None:
        if self.is_warming_up: return

        # rebalance once a month
        if self._rebalance_flag:
            self._rebalance_flag = False
            
            # sort long universe by momentum
            sorted_by_momentum: List = sorted([x for x in self.data.items() if x[1].is_ready and \
                x[0] in self.long_universe and \
                x[0] in data and data[x[0]]], \
                key = lambda x: x[1].current.value, reverse = True)

            if len(sorted_by_momentum) < self._selected_symbol_count:
                self.liquidate()
                return

            long: List[str] = [x[0] for x in sorted_by_momentum[:self._selected_symbol_count]]
            
            # trade execution
            invested: List[str] = [x.key.value for x in self.portfolio if x.value.invested]
            for symbol in invested:
                if symbol not in long:
                    self.liquidate(symbol)
            
            for ticker in long:
                self.set_holdings(ticker, 1 / len(long))
            
# Custom fee model
class CustomFeeModel(FeeModel):
    def GetOrderFee(self, parameters):
        fee = parameters.security.price * parameters.order.absolute_quantity * 0.0
        return OrderFee(CashAmount(fee, "USD"))