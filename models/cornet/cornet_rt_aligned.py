from .cornet_rt import CORnet_RT, Identity


class _CORnet_RT_Aligned(CORnet_RT):
    """CORnet-RT variant that exposes post-cascade passes of a target area.

    Runs the recurrent unroll long enough that after the cascade delay, the
    target area has produced `num_bins` image-driven passes. Each of those
    passes is routed through `aligned_output` so a forward hook fires exactly
    `num_bins` times per forward call, yielding features of shape
    (B, num_bins, C, H, W) for the target area.
    """

    _AREA = None
    _DELAY = None

    def __init__(self, num_bins=18):
        super().__init__(times=self._DELAY + num_bins)
        self.num_bins = num_bins
        self.aligned_output = Identity()

    def forward(self, inp):
        history = self.forward_with_history(inp)
        for feat in history[self._AREA][self._DELAY:self._DELAY + self.num_bins]:
            _ = self.aligned_output(feat)
        return self.decoder(history['IT'][-1])


class CORnet_RT_V1(_CORnet_RT_Aligned):
    _AREA = 'V1'
    _DELAY = 0


class CORnet_RT_V2(_CORnet_RT_Aligned):
    _AREA = 'V2'
    _DELAY = 1


class CORnet_RT_V4(_CORnet_RT_Aligned):
    _AREA = 'V4'
    _DELAY = 2


class CORnet_RT_IT(_CORnet_RT_Aligned):
    _AREA = 'IT'
    _DELAY = 3


class _CORnet_RT_Final(CORnet_RT):
    """CORnet-RT variant that exposes only the final firing of a target area.

    Runs the standard 5-pass unroll and routes `history[area][-1]` through
    `aligned_output`, so the hook fires exactly once per forward call and
    yields static features of shape (B, C, H, W) for the target area. Pair
    with `temporal_ridge` to map the settled state onto a full neural
    timebin trajectory.
    """

    _AREA = None

    def __init__(self):
        super().__init__(times=5)
        self.aligned_output = Identity()

    def forward(self, inp):
        history = self.forward_with_history(inp)
        _ = self.aligned_output(history[self._AREA][-1])
        return self.decoder(history['IT'][-1])


class CORnet_RT_V1_Final(_CORnet_RT_Final):
    _AREA = 'V1'


class CORnet_RT_V4_Final(_CORnet_RT_Final):
    _AREA = 'V4'


class CORnet_RT_IT_Final(_CORnet_RT_Final):
    _AREA = 'IT'


class _CORnet_RT_First(CORnet_RT):
    """CORnet-RT variant that exposes only the first post-cascade firing of a target area.

    Runs the standard 5-pass unroll and routes `history[area][_DELAY]` through
    `aligned_output`, so the hook fires exactly once per forward call and
    yields static features of shape (B, C, H, W) for the target area's first
    image-driven pass. Pair with `temporal_ridge`.
    """

    _AREA = None
    _DELAY = None

    def __init__(self):
        super().__init__(times=5)
        self.aligned_output = Identity()

    def forward(self, inp):
        history = self.forward_with_history(inp)
        _ = self.aligned_output(history[self._AREA][self._DELAY])
        return self.decoder(history['IT'][-1])


class CORnet_RT_V1_First(_CORnet_RT_First):
    _AREA = 'V1'
    _DELAY = 0


class CORnet_RT_V2_First(_CORnet_RT_First):
    _AREA = 'V2'
    _DELAY = 1


class CORnet_RT_V4_First(_CORnet_RT_First):
    _AREA = 'V4'
    _DELAY = 2


class CORnet_RT_IT_First(_CORnet_RT_First):
    _AREA = 'IT'
    _DELAY = 3


class _CORnet_RT_Nth(CORnet_RT):
    """CORnet-RT variant that exposes the Nth post-cascade firing of a target area.

    Unrolls long enough to produce the `_ORDINAL`-th image-driven pass after the
    cascade delay, and routes `history[area][_DELAY + _ORDINAL - 1]` through
    `aligned_output`. The hook fires exactly once per forward call, yielding
    static features of shape (B, C, H, W). Pair with `temporal_ridge`.
    """

    _AREA = None
    _DELAY = None
    _ORDINAL = None  # 1-based: 1 = first firing, 3 = third, 5 = fifth, ...

    def __init__(self):
        super().__init__(times=self._DELAY + self._ORDINAL)
        self.aligned_output = Identity()

    def forward(self, inp):
        history = self.forward_with_history(inp)
        _ = self.aligned_output(
            history[self._AREA][self._DELAY + self._ORDINAL - 1])
        return self.decoder(history['IT'][-1])


class CORnet_RT_V1_Third(_CORnet_RT_Nth):
    _AREA = 'V1'
    _DELAY = 0
    _ORDINAL = 3


class CORnet_RT_V2_Third(_CORnet_RT_Nth):
    _AREA = 'V2'
    _DELAY = 1
    _ORDINAL = 3


class CORnet_RT_V4_Third(_CORnet_RT_Nth):
    _AREA = 'V4'
    _DELAY = 2
    _ORDINAL = 3


class CORnet_RT_IT_Third(_CORnet_RT_Nth):
    _AREA = 'IT'
    _DELAY = 3
    _ORDINAL = 3


class CORnet_RT_V1_Fifth(_CORnet_RT_Nth):
    _AREA = 'V1'
    _DELAY = 0
    _ORDINAL = 5


class CORnet_RT_V2_Fifth(_CORnet_RT_Nth):
    _AREA = 'V2'
    _DELAY = 1
    _ORDINAL = 5


class CORnet_RT_V4_Fifth(_CORnet_RT_Nth):
    _AREA = 'V4'
    _DELAY = 2
    _ORDINAL = 5


class CORnet_RT_IT_Fifth(_CORnet_RT_Nth):
    _AREA = 'IT'
    _DELAY = 3
    _ORDINAL = 5


class CORnet_RT_Decoder(CORnet_RT):
    """CORnet-RT multipass decoder: decodes 18 post-cascade IT firings.

    Runs the recurrent unroll long enough to produce `num_bins` image-driven
    IT passes (t=3..3+num_bins-1), applies `decoder` to each, and routes the
    resulting 1000-dim logits through `aligned_output`. The hook fires
    `num_bins` times per forward call, yielding features of shape
    (B, num_bins, 1000).
    """

    _DELAY = 3

    def __init__(self, num_bins=18):
        super().__init__(times=self._DELAY + num_bins)
        self.num_bins = num_bins
        self.aligned_output = Identity()

    def forward(self, inp):
        history = self.forward_with_history(inp)
        for feat in history['IT'][self._DELAY:self._DELAY + self.num_bins]:
            decoded = self.decoder(feat)
            _ = self.aligned_output(decoded)
        return self.decoder(history['IT'][-1])


class CORnet_RT_Decoder_First(CORnet_RT):
    """CORnet-RT variant that decodes the first meaningful IT pass (t=3).

    Routes `decoder(history['IT'][3])` through `aligned_output` so the hook
    fires once per forward call, yielding 1000-dim logits from the first
    image-driven IT firing.
    """

    def __init__(self):
        super().__init__(times=5)
        self.aligned_output = Identity()

    def forward(self, inp):
        history = self.forward_with_history(inp)
        first_decoded = self.decoder(history['IT'][3])
        _ = self.aligned_output(first_decoded)
        return first_decoded


class _CORnet_RT_Decoder_Nth(CORnet_RT):
    """CORnet-RT variant that decodes the Nth post-cascade IT firing.

    IT's cascade delay is 3, so the Nth firing is at t=3 + _ORDINAL - 1.
    Routes `decoder(history['IT'][t])` through `aligned_output`.
    """

    _DELAY = 3  # IT delay
    _ORDINAL = None  # 1-based

    def __init__(self):
        super().__init__(times=self._DELAY + self._ORDINAL)
        self.aligned_output = Identity()

    def forward(self, inp):
        history = self.forward_with_history(inp)
        idx = self._DELAY + self._ORDINAL - 1
        decoded = self.decoder(history['IT'][idx])
        _ = self.aligned_output(decoded)
        return decoded


class CORnet_RT_Decoder_Third(_CORnet_RT_Decoder_Nth):
    _ORDINAL = 3


class CORnet_RT_Decoder_Fifth(_CORnet_RT_Decoder_Nth):
    _ORDINAL = 5
