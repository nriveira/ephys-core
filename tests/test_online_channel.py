"""detect._own_channel: the online detector's input channel on a sibling Record Node's stream."""
import numpy as np

from ephys_core import detect
from ephys_core.io import TimeSeries


def _ts(chain):
    names = ["A_CH5", "A_CH28", "A_CH8"]
    info = [{"kind": "headstage", "input": 5}, {"kind": "headstage", "input": 28}, {"kind": "headstage", "input": 8}]
    return TimeSeries(np.arange(10) / 10.0, np.zeros((10, 3)), names, channel_info=info, stream="BroadbandStream-A",
                      recording_meta={"signal_chain": chain, "stream_channels": {}})


def test_sibling_stream_maps_by_headstage_input():
    chain = [{"name": "Channel Map", "on_path": True}, {"name": "Ripple Detector", "on_path": False}]
    assert detect._own_channel(_ts(chain), "BroadbandStream-B", 8) == "A_CH8"


def test_sibling_stream_with_its_own_channel_map_is_unknown():
    chain = [{"name": "Channel Map", "on_path": False}, {"name": "Ripple Detector", "on_path": False}]
    assert detect._own_channel(_ts(chain), "BroadbandStream-B", 8) is None
