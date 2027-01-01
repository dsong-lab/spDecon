"""Check that labeled inputs agree before solvers convert them to arrays."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_raises_regex

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spDecon.histology import fit_histology
from spDecon.multiomics import fit_multiomics
from spDecon.multisample import fit_multisample
from spDecon.reference import cell_fractions, fit_reference
from spDecon.spatial import spatial_graph


def main():
    spots = ['s1', 's2']
    types = ['A', 'B']
    p = pd.DataFrame([[.5, .5], [.8, .2]], index=spots, columns=types)
    yields = pd.Series([2., 1.], index=types)
    expected = [[1/3, 2/3], [2/3, 1/3]]
    for weights in (p, p.to_numpy()):
        for per_cell in (yields, yields.to_numpy()):
            result = cell_fractions(weights, per_cell)
            assert isinstance(result, np.ndarray)
            assert_allclose(result, expected)
    assert_allclose(cell_fractions(p.iloc[:, ::-1], yields.iloc[::-1]), np.array(expected)[:, ::-1])
    for labels in (['B', 'A'], ['A', 'C'], ['A', 'A'], ['A', None], ['A', '']):
        with assert_raises_regex(ValueError, 'Cell type'):
            cell_fractions(p, yields.set_axis(labels))
    with assert_raises_regex(ValueError, 'unique'):
        cell_fractions(p.set_axis(['A', 'A'], axis=1), yields.set_axis(['A', 'A']))
    with assert_raises_regex(ValueError, 'positive'):
        cell_fractions(p, [2., 0.])
    with assert_raises_regex(ValueError, 'nonempty'):
        cell_fractions(np.empty((0, 2)), yields)

    genes = ['g1', 'g2']
    counts = pd.DataFrame([[5, 5], [8, 2]], index=spots, columns=genes)
    reference = pd.DataFrame([[2, 0], [0, 1]], index=types, columns=genes)
    opts = dict(device='cpu', verbose=False)
    fit = fit_reference(counts, reference, initial_proportions=p, **opts)
    assert_allclose(fit.proportions, p)
    for bad in (p.iloc[::-1], p.iloc[:, ::-1]):
        with assert_raises_regex(ValueError, 'same order'):
            fit_reference(counts, reference, initial_proportions=bad, **opts)
    for x, ref in ((counts.iloc[:, ::-1], reference), (counts, reference.iloc[:, ::-1])):
        with assert_raises_regex(ValueError, 'gene_ids'):
            fit_reference(x, ref, gene_ids=genes, reference_gene_ids=genes, **opts)

    xy = pd.DataFrame([[0, 0], [1, 0]], index=spots, columns=['x', 'y'])
    meta = pd.DataFrame({'sample_id': 'sample', 'section_id': 'section'}, index=spots)
    i, j, _, _ = spatial_graph(xy, meta.section_id)
    assert list(zip(i, j)) == [(0, 1)]
    with assert_raises_regex(ValueError, 'section/block'):
        spatial_graph(xy, ['section', None])
    with assert_raises_regex(ValueError, 'Spot'):
        spatial_graph(xy, meta.section_id.iloc[::-1])
    with assert_raises_regex(ValueError, 'Spot'):
        fit_histology(counts, None, xy.iloc[::-1], 2, **opts)
    with assert_raises_regex(ValueError, 'Spot'):
        fit_multisample(counts, meta, 2, coordinates=xy.iloc[::-1], **opts)

    assays = {'RNA': counts, 'protein': counts.copy()}
    with assert_raises_regex(ValueError, 'Spot'):
        fit_multiomics(assays, 2, coordinates=xy.iloc[::-1], **opts)
    with assert_raises_regex(ValueError, 'Assay'):
        fit_multiomics(assays, 2, assay_weights=pd.Series([1, 2], index=['protein', 'RNA']), **opts)
    refs = dict.fromkeys(assays, reference)
    with assert_raises_regex(ValueError, 'Cell type'):
        fit_multiomics(assays, references=refs, initial_proportions=p.iloc[:, ::-1], **opts)
    fit = fit_multiomics(assays, references=refs, initial_proportions=p, coordinates=xy,
                         assay_weights=pd.Series([1, 2], index=list(assays)), max_iter=1, **opts)
    assert_allclose(fit.extra['assay_weights'], [1/3, 2/3])
    print('PASS: ordered cell fractions, reference inputs, spatial spot IDs and assay weights.')


if __name__ == '__main__':
    main()
