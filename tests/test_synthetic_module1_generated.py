"""Lightweight consistency checks for installed synthetic-case Module 1 databases.

These tests verify schemas and accounting. They do not rerun GDAL preprocessing
or independently certify the environmental/engineering assumptions.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
CASE=ROOT/'examples/synthetic_case'
M1=CASE/'generated_databases/module_1'
CASE_M1=CASE/'generated_databases/module_1'


class TestSyntheticModule1(unittest.TestCase):
    def test_graph_population_conservation(self):
        d=pd.read_csv(M1/'subcatchments/subcatchment_all.csv')
        self.assertEqual(list(d.idx_node.astype(int)),list(range(9)))
        town=[f'population_served__town_{i}' for i in range(4)]
        self.assertTrue(set(town).issubset(d.columns))
        self.assertTrue(np.allclose(d[town].sum(axis=1),d.population_served,atol=1e-6))
        self.assertAlmostEqual(float(d.population_served.sum()),15000,places=5)
        self.assertTrue(np.isfinite(d[['network_length','land_cost','population_served']].to_numpy(float)).all())
        self.assertTrue((d[['network_length','land_cost','population_served']]>=0).all().all())

    def test_omitted_candidate_tables(self):
        p=M1/'subcatchments'
        for i in range(9):
            d=pd.read_csv(p/f'subcatchment__missing_outlet_{i:03}.csv')
            self.assertEqual(len(d),8)
            self.assertEqual(set(d.idx_node.astype(int)),set(range(9))-{i})
            self.assertTrue(d.idx_node.is_unique)
            self.assertTrue(np.isfinite(d.select_dtypes(include=np.number).to_numpy()).all())
            self.assertTrue(0<=d.population_served.sum()<=15000+1e-5)

    def test_radius_tables(self):
        lookup={
            'population_per_town':([f'population__town_{i}' for i in range(4)],'population_per_town'),
            'area_per_reuse':(['area__agricultural','area__urban'],'area_per_reuse'),
            'reuse_network_length':(['reuse_network_length'],'reuse_network_length'),
        }
        for folder,(fields,prefix) in lookup.items():
            for i in range(9):
                d=pd.read_csv(M1/folder/f'{prefix}__outlet_{i:03}.csv')
                self.assertEqual(len(d),200)
                self.assertTrue(set(['radius']+fields).issubset(d.columns))
                r=d.radius.to_numpy(float)
                self.assertAlmostEqual(float(r[0]),0,places=6)
                self.assertAlmostEqual(float(r[-1]),1000,places=6)
                self.assertTrue((np.diff(r)>0).all())
                values=d[fields].to_numpy(float)
                self.assertTrue(np.isfinite(values).all())
                self.assertTrue((values>=-1e-8).all())
                self.assertTrue((np.diff(values,axis=0)>=-1e-7).all())

    def test_runtime_table_paths_and_hashes(self):
        from src.modules import config
        import hashlib
        self.assertEqual(Path(config.EXP_RESULTS_BASE_DIR_PATH), M1)
        manifest=json.loads((M1/'PROVENANCE.json').read_text())
        for rel, expected in manifest['active_files_sha256'].items():
            self.assertEqual(hashlib.sha256((M1/rel).read_bytes()).hexdigest(),expected,rel)

    def test_provenance(self):
        p=M1/'PROVENANCE.json'
        d=json.loads(p.read_text(encoding='utf-8'))
        self.assertIn('source_zip_sha256',d)
        self.assertEqual(d['candidate_count'],9)
        self.assertAlmostEqual(d['total_population'],15000)
        self.assertEqual(d['status'],'OWNER_CONFIRMED_GENERATOR_EXECUTION')


if __name__=='__main__':unittest.main()
