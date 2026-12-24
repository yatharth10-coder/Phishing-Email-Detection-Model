import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from phishing.features import (signals, extract_urls, normalize_text, feature_record, url_observations,
                               FEATURE_NAMES, MAX_EMAIL_CHARS, VOCABULARY)
from phishing.data import load_dataset, split_dataset, DATASET_PATH
from phishing.model import train_and_evaluate, classify

class FeatureTests(unittest.TestCase):
    def test_extract_url_count(self):
        text="See http://training.invalid/a and https://safe.example/help."
        self.assertEqual(extract_urls(text),["http://training.invalid/a","https://safe.example/help"])
        self.assertEqual(signals(text)["URL count"],2)
        self.assertEqual(signals(text)["Plain HTTP URLs"],1)

    def test_ip_host_and_userinfo(self):
        observed = signals("http://192.0.2.1/path https://user@training.invalid")
        self.assertEqual(observed["IP-address hosts"],1)
        self.assertEqual(observed["URLs with userinfo"],1)

    def test_bare_www_scheme_not_inferred(self):
        rows=url_observations('www.training.invalid/path')
        self.assertEqual(rows[0]['Scheme'],'unspecified')
        self.assertEqual(signals('www.training.invalid/path')['Plain HTTP URLs'],0)

    def test_inert_hosts(self):
        rows=url_observations("https://safe.example/path?q=secret")
        self.assertEqual(rows[0]["Host (defanged)"],"safe[.]example")
        self.assertNotIn("secret",json.dumps(rows))
        self.assertNotIn("https://",json.dumps(rows))

    def test_many_labels_punycode(self):
        s=signals("https://xn--example.a.b.c.invalid")
        self.assertEqual(s["Punycode hostnames"],1)
        self.assertEqual(s["Hosts with many labels"],1)

    def test_malformed_url_does_not_crash(self):
        s=signals("https://[bad.invalid/ Notice")
        self.assertEqual(s["URL count"],1)
        self.assertEqual(s["IP-address hosts"],0)

    def test_keyword_case_insensitive(self):
        s=signals("URGENT! Verify account now. Urgent notice.")
        self.assertGreaterEqual(s["Urgency terms"],2)
        self.assertGreaterEqual(s["Account / credential terms"],2)
        self.assertEqual(s["Exclamation marks"],1)

    def test_no_partial_keyword(self):
        self.assertEqual(signals("urgently")["Urgency terms"],0)

    def test_normalization(self):
        s=normalize_text("mail to alice@example.org or https://safe.example/123 invoice 246")
        self.assertNotIn("alice",s)
        self.assertNotIn("safe.example",s)
        self.assertNotIn("246",s)

    def test_feature_record_whitelist(self):
        r=feature_record("MysteriousPerson 555-0100 alice@example.org project report https://safe.example/x")
        self.assertTrue(set(r["text"].split()).issubset(VOCABULARY))
        self.assertNotIn("mysteriousperson",r["text"])
        self.assertNotIn("alice",r["text"])
        self.assertNotIn("safe.example",r["text"])
        self.assertEqual(r["URL count"],1)

    def test_counts_capped(self):
        r=feature_record("urgent "*100)
        self.assertEqual(r["text"].split().count("urgent"),10)
        self.assertEqual(r["Urgency terms"],10)

    def test_input_limit(self):
        with self.assertRaises(ValueError):
            feature_record("a"*(MAX_EMAIL_CHARS+1))
        with self.assertRaises(ValueError):
            signals(None)

    def test_zero_signal_case(self):
        self.assertTrue(all(v==0 for v in signals("").values()))

class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame=load_dataset()

    def test_dataset_metadata_consistency(self):
        m=json.loads(DATASET_PATH.with_name("dataset_metadata.json").read_text())
        self.assertEqual(len(self.frame),m["prepared_records"])
        self.assertEqual(self.frame.group.nunique(),m["prepared_groups"])
        with DATASET_PATH.open("rb") as f:
            self.assertEqual(hashlib.file_digest(f,"sha256").hexdigest(),m["prepared_sha256"])
        self.assertEqual(m["source_records"],18650)
        total_excluded=sum(v for k,v in m.items() if k.startswith("excluded_"))
        self.assertEqual(m["source_records"]-total_excluded,m["prepared_records"])

    def test_binary_labels_and_numeric(self):
        self.assertEqual(set(self.frame.label),{0,1})
        self.assertTrue(self.frame[list(FEATURE_NAMES)].ge(0).all().all())
        self.assertTrue(self.frame[list(FEATURE_NAMES)].le(10).all().all())

    def test_no_exact_feature_duplicates(self):
        self.assertFalse(self.frame.duplicated().any())

    def test_groups_do_not_cross_split(self):
        train,test=split_dataset(self.frame)
        self.assertFalse(set(train.group)&set(test.group))
        self.assertEqual(len(train)+len(test),len(self.frame))
        self.assertEqual(set(train.label),{0,1})
        self.assertEqual(set(test.label),{0,1})

    def test_reproducible_split(self):
        a,b=split_dataset(self.frame)
        c,d=split_dataset(self.frame)
        self.assertEqual(a.group.tolist(),c.group.tolist())
        self.assertEqual(b.group.tolist(),d.group.tolist())

    def test_group_split_ratio(self):
        a,b=split_dataset(self.frame)
        ratio=b.group.nunique()/self.frame.group.nunique()
        self.assertAlmostEqual(ratio,0.2,places=2)

    def test_reject_unprepared_csv(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"bad.csv"
            pd.DataFrame([{"text":"hello","label":0}]).to_csv(path,index=False)
            with self.assertRaises(ValueError): load_dataset(path)

    def test_reject_group_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"bad.csv"
            frame=self.frame.iloc[:30].copy()
            frame.loc[0,"group"]="wrong"
            frame.to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError,"fingerprints"): load_dataset(path)

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model,cls.ev=train_and_evaluate()

    def test_model_is_naive_bayes(self):
        self.assertEqual(type(self.model.named_steps["classifier"]).__name__,"MultinomialNB")

    def test_matrix_matches_test(self):
        self.assertEqual(sum(map(sum,self.ev.matrix)),self.ev.test_size)
        tn,fp=self.ev.matrix[0]
        fn,tp=self.ev.matrix[1]
        self.assertAlmostEqual((tn+tp)/self.ev.test_size,self.ev.accuracy)
        self.assertAlmostEqual(tp/(tp+fn),self.ev.classification["Phishing"]["recall"])

    def test_evaluation_beats_baseline(self):
        self.assertGreater(self.ev.accuracy,self.ev.baseline_accuracy)
        self.assertGreater(self.ev.classification["Phishing"]["recall"],0)

    def test_score_sum(self):
        r=classify(self.model,"An ordinary project meeting and research report discussion.")
        self.assertEqual(set(r["scores"]),{"Safe","Phishing"})
        self.assertAlmostEqual(sum(r["scores"].values()),1.0)
        self.assertIn(r["label"],("Safe","Phishing"))

    def test_synthetic_safe_sample(self):
        r=classify(self.model,"Subject: Team meeting notes\n\nThe project meeting is scheduled for Thursday. The agenda and research report are ready for the team to review. Please discuss the plan with your manager during the meeting.")
        self.assertEqual(r["label"],"Safe")

    def test_synthetic_phishing_sample(self):
        r=classify(self.model,"Subject: Account warning\n\n[Training excerpt] Final notice: urgent account verification and password update demanded. The message claims the account expires immediately and references http://training.invalid/review. No genuine recipient or working service.")
        self.assertEqual(r["label"],"Phishing")
        self.assertEqual(r["signals"]["URL count"],1)

    def test_short_input_warning(self):
        r=classify(self.model,"hello")
        self.assertTrue(r["short_input"])

    def test_blank_rejected(self):
        with self.assertRaises(ValueError):
            classify(self.model,"  ")

    def test_report_does_not_contain_raw_text(self):
        r=classify(self.model,"ConfidentialPlaceholderName this is a project meeting.")
        self.assertNotIn("ConfidentialPlaceholderName",json.dumps(r))

    def test_metrics_json(self):
        decoded=json.loads(json.dumps(self.ev.as_dict()))
        self.assertEqual(decoded["dataset_size"],self.ev.train_size+self.ev.test_size)

if __name__=="__main__": unittest.main()
