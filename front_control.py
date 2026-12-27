"""Run a separate, pinned Papyrus Front checkout on the same masked inputs."""

import numpy as np

from ripple import SIDE

REF = "f726091decaf2c4d399ce1e45798fc1288355a28"


def solver(volume):
    from papyrus_front.correction import Corrector
    from papyrus_front.field import Field
    from papyrus_front.trace import solve

    model = Corrector()

    def fetch(index, extent):
        block = volume.block(*index).reshape((SIDE,) * 3)
        return block[tuple(slice(n) for n in extent)]

    def run(seed, known, area, pitch, extra):
        if not (seed[~known] == -1).all():
            raise ValueError("Remove all hidden vertices before inference")
        with Field.from_tiles(tuple(map(int, volume.end[::-1])), fetch) as field:
            out = solve(
                field, seed, known, area, pitch=pitch, corrector=model, overhang=extra
            )
        np.testing.assert_array_equal(out.xyz[out.known], seed[known])
        if out.requested.sum() != area.sum():
            raise ValueError("Changed request size")
        return np.where(out.valid[..., None], out.xyz, -1)

    return run
