# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
# Validates the runtime model catalogue (models.tsv), same rules Pithos
# applies to its own catalogue: exact field count, id/file/sha/url formats,
# no duplicate ids or file names, and companions (ID.mmproj) after their base.
import re
import unittest
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / 'models.tsv'
FIELDS = ['id', 'file', 'bytes', 'sha256', 'status', 'ram_gb', 'url', 'description']


def rows():
    out = []
    for line in MODELS.read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        out.append(line.split('\t'))
    return out


class ModelsTsv(unittest.TestCase):
    def test_rows_exist(self):
        self.assertTrue(rows(), 'models.tsv has no model rows')

    def test_field_count_and_formats(self):
        for row in rows():
            self.assertEqual(len(row), len(FIELDS), row[:2])
            rid, file, nbytes, sha, status, ram, url = row[:7]
            self.assertRegex(rid, r'^[a-z0-9][a-z0-9.-]{0,63}$')
            self.assertRegex(file, r'^[A-Za-z0-9][A-Za-z0-9._-]{0,200}\.gguf$')
            self.assertRegex(nbytes, r'^[1-9][0-9]{0,15}$')
            self.assertRegex(sha, r'^[0-9a-f]{64}$')
            self.assertIn(status, ('validated', 'experimental'))
            self.assertRegex(ram, r'^[0-9]{1,4}$')
            self.assertTrue(url.startswith('https://'), url)
            self.assertNotIn(' ', url)
            self.assertTrue(row[7].strip(), rid)

    def test_unique_ids_and_files(self):
        ids = [r[0] for r in rows()]
        files = [r[1] for r in rows()]
        self.assertEqual(len(ids), len(set(ids)), 'duplicate model id')
        self.assertEqual(len(files), len(set(files)), 'duplicate file name')

    def test_one_validated_default(self):
        validated = [r[0] for r in rows() if r[4] == 'validated']
        self.assertTrue(validated, 'no validated model: --download-model has no default')
        # The first validated row is also the UI first-launch default
        # (DefaultChatModelId); pinning it here keeps the two in lockstep.
        self.assertEqual(validated[0], 'ministral-3-3b-reasoning-2512-q4km')

    def test_companions_follow_their_base(self):
        seen = set()
        for row in rows():
            seen.add(row[0])
            base = re.sub(r'\.(mmproj|part[0-9]+)$', '', row[0])
            if base != row[0]:
                self.assertIn(base, seen, f'{row[0]} appears before {base}')


if __name__ == '__main__':
    unittest.main()
