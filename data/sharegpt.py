from __future__ import annotations
import os
from re import T
from typing import Any, Dict, List, Tuple
from abc import abstractmethod
import ast
import pandas as pd
from tqdm import tqdm

import json
from datasets import Dataset
import pandas as pd
import numpy as np

import hashlib
import pickle
import logging

logger = logging.getLogger(__name__)


class DuplicateFilter(object):
    def __init__(self):
        self.msgs = set()

    def filter(self, record):
        rv = record.msg not in self.msgs
        self.msgs.add(record.msg)
        return rv


dup_filter = DuplicateFilter()

logger.addFilter(dup_filter)


TEST_CONFIG: Dict[str, Any] = {
    "to_filter": True,
    "to_replace": False,
    "to_unroll": True,
    "min_images_per_dialog": 1,
    "n_samples": 1100,
    "to_split": True,
}


def hash_dataset(dataset):
    dataset_bytes = pickle.dumps(dataset)
    hash_obj = hashlib.sha256()
    hash_obj.update(dataset_bytes)
    return hash_obj.hexdigest()


class Utterance:
    text: str
    images: List[str]
    captions: List[str] | None
    speaker: str | None

    def __init__(
        self,
        text: str,
        speaker: str | None = None,
        images: List[str] | None = None,
        captions: List[str] | None = None,
    ):
        self.text = text
        self.speaker = speaker
        self.images = images if images else []
        self.captions = captions
        if self.captions is not None:
            assert len(self.images) == len(
                self.captions
            ), f"Number of images ({len(self.images)}) and captions ({len(self.captions)}) should be equal"

    def split(self) -> List[Tuple[Utterance, str]]:
        l = len(self.text)
        splits = []
        for i in range(0, l + 1):
            utr = Utterance(self.text[:i], self.speaker, self.images, self.captions)
            splits.append((utr, self.text[i:]))
        return splits

    def add_image(self, image: str, caption: str | None = None):
        self.images.append(image)
        if caption is not None:
            if self.captions is None:
                self.captions = []
            self.captions.append(caption)
            assert len(self.images) == len(
                self.captions
            ), f"Number of images ({len(self.images)}) and captions ({len(self.captions)}) should be equal"

    def format_utterance(self) -> str:
        if self.captions is not None:
            return "".join([f"[{caption}]" for caption in self.captions]) + self.text
        return "".join(["[" + image + "]" for image in self.images] + [self.text])

    def __repr__(self) -> str:
        return self.format_utterance()


class Dialog:
    idx: str
    utterances: List[Utterance]

    def __init__(self, utterances: Any, idx: str = ""):
        if isinstance(utterances, list) and all(
            [isinstance(utterance, Utterance) for utterance in utterances]
        ):
            self.utterances = utterances
        else:
            self.utterances = self.get_utterances(utterances)

        self.idx = idx

    def __getitem__(self, item: int) -> Utterance:
        return self.utterances[item]

    def __len__(self) -> int:
        return len(self.utterances)

    def __iter__(self):
        return iter(self.utterances)

    def format_dialog(self) -> str:
        return "\n".join(
            [self.idx]
            + [
                f"{utterance.speaker}: {utterance.format_utterance()}"
                for utterance in self.utterances
            ]
        )

    def unroll(self) -> List[Dialog]:
        return [
            Dialog(self.utterances[:i], self.idx + "__u" + str(i))
            for i in range(1, len(self.utterances) + 1)
        ]

    def create_splits(self) -> List[Tuple[Dialog, str]]:
        context = self.utterances[:-1]
        response = self.utterances[-1]
        response_splits = response.split()
        return [
            (
                Dialog(context + [response_split[0]], self.idx + "__s" + str(i)),
                response_split[1],
            )
            for i, response_split in enumerate(response_splits)
        ]

    @property
    def context(self) -> List[Utterance]:
        return self.utterances[:-1]

    @property
    def response(self) -> Utterance:
        return self.utterances[-1]

    @property
    def character_count(self) -> int:
        """
        Sum of the character count in text of all utterances in the dialog. Images are not counted.
        """
        return sum([len(utterance.text) for utterance in self.utterances])

    @property
    def level(self) -> int:
        """
        Level of the dialog. Level is defined as following:
        Level 0: raw dialogs with no unrolling or splitting. have idx of the form "te_bst:806"
        Level 1: unrolled dialogs. have idx of the form "te_bst:806__u11"
        Level 2: split dialogs. have idx of the form "te_bst:806__u11__s0"
        """
        unrolled_flag = "__u" in self.idx
        split_flag = "__s" in self.idx
        if split_flag:
            return 2
        if unrolled_flag:
            return 1
        return 0

    @abstractmethod
    def get_utterances(self, inp: Any) -> List[Utterance]:
        pass
    
class ShareGPT(Dialog):
    def get_utterances(self, inp: Any) -> List[Utterance]:
        dialogue = inp["conversations"]
        utterances = []
        for d in dialogue:
            text = d["value"]
            speaker = d["from"]
            utterances.append(Utterance(text, speaker, None))
        return utterances

if __name__ == "__main__":
    with open ("/home/bishals/external/Chat-AutoSuggest-Project/data/cSGP/ShareGPT_V3_unfiltered_cleaned_split_no_imsorry.json", "r") as f:
        data = json.load(f)
    
    dialogs = []
    for d in tqdm(data):
        dialog = ShareGPT(d, d["id"])
        dialogs.append(dialog)
    
    print(len(dialogs))
    
    with open ("/home/bishals/external/Chat-AutoSuggest-Project/data/cSGP/ShareGPT_V3_unfiltered_cleaned_split_no_imsorry.pkl", "wb") as f:
        pickle.dump(dialogs, f)
    
    print("Done")