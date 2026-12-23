import numpy as np
import pandas as pd
from research.root_cause_repair.run_root_cause_repair import resolve_event, RangeTouchIndex


def bars(rows):
    return pd.DataFrame(rows)


def event(direction="BUY", entry=101.0, sl=99.0, tp=105.0):
    return {"signal_index":0,"direction":direction,"entry":entry,"sl":sl,"tp":tp}


def test_gold_buy_entry_uses_ask_not_bid():
    x=bars([
        {"bid_High":100.8,"bid_Low":100.2,"ask_High":101.2,"ask_Low":100.7},
        {"bid_High":100.9,"bid_Low":100.3,"ask_High":101.2,"ask_Low":100.8},
    ])
    result=resolve_event(event(),x,"GOLD")
    assert result["activation"]==1


def test_gold_sell_entry_uses_bid_not_ask():
    x=bars([
        {"bid_High":101.2,"bid_Low":100.7,"ask_High":101.6,"ask_Low":101.0},
        {"bid_High":101.2,"bid_Low":100.8,"ask_High":101.6,"ask_Low":101.1},
    ])
    result=resolve_event(event("SELL",101.0,103.0,97.0),x,"GOLD")
    assert result["activation"]==1


def test_gold_buy_exit_uses_bid_and_sl_wins_same_bar():
    x=bars([
        {"bid_High":100.8,"bid_Low":100.2,"ask_High":101.2,"ask_Low":100.7},
        {"bid_High":105.2,"bid_Low":98.8,"ask_High":104.9,"ask_Low":99.1},
    ])
    result=resolve_event(event(),x,"GOLD")
    assert result["outcome"]=="SL"


def test_unactivated_event_is_censored_not_a_loss():
    x=bars([
        {"bid_High":100.0,"bid_Low":99.0,"ask_High":100.2,"ask_Low":99.2},
        {"bid_High":100.5,"bid_Low":99.5,"ask_High":100.7,"ask_Low":99.7},
    ])
    result=resolve_event(event(),x,"GOLD")
    assert result["entry_status"]=="CENSORED_NO_ENTRY"
    assert result["outcome"] is None


def test_activated_but_unresolved_is_censored_active():
    x=bars([
        {"bid_High":100.8,"bid_Low":100.2,"ask_High":101.2,"ask_Low":100.7},
        {"bid_High":102.0,"bid_Low":100.0,"ask_High":102.3,"ask_Low":100.5},
    ])
    result=resolve_event(event(),x,"GOLD")
    assert result["entry_status"]=="ACTIVATED"
    assert result["outcome"]=="CENSORED_ACTIVE"



def test_range_touch_index_returns_first_future_touch_only():
    index=RangeTouchIndex(
        high=np.array([100.0,100.8,101.2,102.0]),
        low=np.array([99.0,99.4,100.2,101.0]),
    )
    assert index.first_touch(101.0,1)==2
    assert index.first_touch(101.0,3) is None


def test_range_touch_index_finds_first_barrier_candle():
    index=RangeTouchIndex(
        high=np.array([100.0,103.0,106.0,107.0]),
        low=np.array([99.0,100.0,100.5,98.0]),
    )
    assert index.first_barrier(99.0,105.0,"BUY",1)==1
