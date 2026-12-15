import numpy as np

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.inference.generation import (
    Collector,
    Generation,
    GraphReader,
    sample_chunks,
    sample_graphs,
)
from enveda_casmi.modeling.tokens import SpectrumTokens
from enveda_casmi.modular.formulas import FormulaList


def draw_structures(
    model,
    tokens: SpectrumTokens,
    lists: list[FormulaList],
    samples: int,
    config: ExperimentConfig,
    random: np.random.Generator,
    packed_descriptors: bool = False,
    tight_chunks: bool = False,
    workers: int | None = None,
) -> GraphReader:
    collectors = [Collector(item.formulas, config) for item in lists]
    drawn = [
        (index, item.draw(samples, random))
        for index, item in enumerate(lists)
        if len(item.formulas)
    ]
    reader = GraphReader(
        collectors,
        config.fingerprint,
        packed_descriptors=packed_descriptors,
        workers=workers,
    )
    if drawn:
        formulas = np.concatenate([part for _, part in drawn])
        owners = np.concatenate([np.full(len(part), index) for index, part in drawn])
        sizes = formulas[:, 1:].sum(axis=1)
        order = np.argsort(sizes, kind="stable")
        for chosen in sample_chunks(
            sizes[order], config.generation.sample_batch, tight=tight_chunks
        ):
            chosen = order[chosen]
            sample_graphs(
                model, tokens, reader.recorders, owners[chosen], formulas[chosen]
            )
            reader.submit()
    return reader


def sample_structures(
    model,
    tokens: SpectrumTokens,
    lists: list[FormulaList],
    samples: int,
    config: ExperimentConfig,
    random: np.random.Generator,
    packed_descriptors: bool = False,
    tight_chunks: bool = False,
    workers: int | None = None,
) -> list[Generation]:
    return draw_structures(
        model,
        tokens,
        lists,
        samples,
        config,
        random,
        packed_descriptors=packed_descriptors,
        tight_chunks=tight_chunks,
        workers=workers,
    ).results()
