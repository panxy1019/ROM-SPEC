"""Fixed-shape training graph. The caller owns the optimizer, sampling and dev decisions."""

import torch


class GradientReplay:
    def __init__(self, parameters, draw, evaluate_gradient):
        self.parameters=tuple(parameters)
        self.inputs=draw.detach().clone()
        self.buffers=tuple(torch.zeros_like(p) for p in self.parameters)
        self.evaluate_gradient=evaluate_gradient

        stream=torch.cuda.Stream(device=draw.device)
        main=torch.cuda.current_stream(device=draw.device)
        self.bind_buffers()
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            self.run()
            self.run()
        main.wait_stream(stream)

        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.results=self.run()

    def bind_buffers(self):
        for p,grad in zip(self.parameters,self.buffers,strict=True):
            p.grad=grad

    def run(self):
        for grad in self.buffers:
            grad.zero_()
        return self.evaluate_gradient(self.inputs)

    def __call__(self, draw):
        self.bind_buffers()
        self.inputs.copy_(draw)
        self.graph.replay()
        return self.results
