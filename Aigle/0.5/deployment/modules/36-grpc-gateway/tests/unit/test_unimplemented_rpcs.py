"""No RPC in the contract may be an unbuilt placeholder without being listed here.

GetJobStatus and StreamVideo, the last two placeholders, were removed (VIE01-601) in favour of
GetJob/WatchJob and StreamVideoSegment.
"""
from __future__ import annotations

import inspect

from raptor.v1 import raptor_pb2
from server import RaptorServiceServicer

# RPCs that are in the proto but answer UNIMPLEMENTED. A new placeholder must be added here,
# together with a test of what it answers.
_UNBUILT: set[str] = set()


def test_the_list_covers_every_rpc_the_servicer_aborts_with_unimplemented():
    placeholders = {
        name
        for name, member in inspect.getmembers(RaptorServiceServicer, inspect.isfunction)  # coroutines and generators
        if "UNIMPLEMENTED" in inspect.getsource(member) and "not implemented in this phase" in inspect.getsource(member)
    }
    assert placeholders == _UNBUILT


def test_every_rpc_in_the_contract_has_a_handler():
    methods = {m.name for m in raptor_pb2.DESCRIPTOR.services_by_name["RaptorService"].methods}
    assert methods <= set(vars(RaptorServiceServicer))


def test_the_removed_rpcs_are_gone_from_the_contract():
    methods = {m.name for m in raptor_pb2.DESCRIPTOR.services_by_name["RaptorService"].methods}
    assert not methods & {"GetJobStatus", "StreamVideo"}
    assert {"GetJob", "WatchJob", "StreamVideoSegment"} <= methods
