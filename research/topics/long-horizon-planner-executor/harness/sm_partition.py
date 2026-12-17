"""One planner phase on an SM partition: a green-context stream of N SMs (driver green-context API, built as
experiments/green_ctx/libgreen_stream.so).

Inside `active()` the frontend's capture / replay stream (`llm._graph_stream`) and PyTorch's current stream are the
green stream, so eager kernels run on the partition and graphs recorded there keep the partition when replayed (a
graph's SM set is fixed at capture). Outside it, work uses the ordinary stream and all SMs. The backend holds one
instance per phase (decode, prefill). Thor's smallest partition is 8 SMs (smCoscheduledAlignment 8).
"""
from __future__ import annotations

import ctypes
from collections.abc import Iterator
from contextlib import contextmanager

import torch


class SmPartition:
    def __init__(self, llm: object, n_sms: int, lib_path: str) -> None:
        lib = ctypes.CDLL(lib_path)
        lib.green_stream_create.restype = ctypes.c_uint64
        lib.green_stream_create.argtypes = [ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)] * 3
        got, min_part, align = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        handle = lib.green_stream_create(n_sms, ctypes.byref(got), ctypes.byref(min_part), ctypes.byref(align))
        if handle == 0:
            raise RuntimeError(f"green stream of {n_sms} SMs could not be created")
        self.llm = llm
        self.sms = got.value
        self.green = torch.cuda.ExternalStream(handle)
        self.ordinary: torch.cuda.Stream = llm._graph_stream

    @contextmanager
    def active(self) -> Iterator[None]:
        caller = torch.cuda.current_stream()
        self.green.wait_stream(caller)
        self.green.wait_stream(self.ordinary)
        self.llm._graph_stream = self.green
        try:
            with torch.cuda.stream(self.green):
                yield
        finally:
            self.llm._graph_stream = self.ordinary
            caller.wait_stream(self.green)
            self.ordinary.wait_stream(self.green)
