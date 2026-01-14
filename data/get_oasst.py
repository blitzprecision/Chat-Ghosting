from __future__ import annotations
import datasets
from abc import abstractmethod
from typing import List, Tuple

import pandas as pd
from datasets import load_dataset
from treelib import Tree

import pickle as pkl

from tqdm import tqdm
# set some pandas options to make the output more readable
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_columns", 500)
pd.set_option("display.width", 1000)


def add_tree_level(df):
    """helper function to add tree level to a df"""

    # if tree level already exists, return df
    if "tree_level" in df.columns:
        return df

    else:
        tree_level_map = {}

        # iterate over rows in df
        for i, row in df.iterrows():
            message_id = row["message_id"]
            parent_id = row["parent_id"]

            # if parent_id is None, then it is a root message
            if parent_id is None:
                tree_level_map[message_id] = 0
            # if parent_id is the same as message_tree_id, then it is a direct reply to the root message
            elif parent_id == row["message_tree_id"]:
                tree_level_map[message_id] = 1
            # else just look up the tree level of the parent_id and add 1
            else:
                tree_level_map[message_id] = tree_level_map[parent_id] + 1

        # create a df from the tree_level_map and merge it with the original df
        df_tree_level_map = (
            pd.DataFrame.from_dict(tree_level_map, orient="index", columns=["tree_level"])
            .reset_index()
            .rename(columns={"index": "message_id"})
        )

        return df.merge(df_tree_level_map, on="message_id")



DATA = "OpenAssistant/oasst1"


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
            return (
                "".join([f"[{caption}]" for caption in self.captions])
                + self.text
            )
        return "".join(
            ["[" + image + "]" for image in self.images] + [self.text]
        )

    def __repr__(self) -> str:
        return self.format_utterance()


class Dialog:
    idx: str
    utterances: List[Utterance]

    def __init__(self, utterances: List[Utterance] | str, idx: str = ""):
        if isinstance(utterances, str):
            self.utterances = self.get_utterances(utterances)
        else:
            self.utterances = utterances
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
                Dialog(
                    context + [response_split[0]], self.idx + "__s" + str(i)
                ),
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
    def get_utterances(self, inp: str) -> List[Utterance]:
        pass




def tree_dfs(tree, node, utts, all_dialogs, to_add):
    if len(tree.children(node.identifier)) == 0 and to_add:
        all_dialogs.append(Dialog(utts.copy()))
    for child in tree.children(node.identifier):
        child_data = child.data
        # print(child_data)
        utterance = Utterance(child_data["text"], speaker=child_data["role"])
        utts.append(utterance)
        tree_dfs(tree, child, utts, all_dialogs, child_data["lang"] == "en" and to_add)
        utts.pop()




def get_dialogs(df: pd.DataFrame) -> List[Dialog]:
    message_tree_ids = df["message_tree_id"].unique()
    print(f"Number of message trees: {len(message_tree_ids)}")
    all_dialogs = []
    for message_tree_id in tqdm(message_tree_ids, desc="Processing message trees"):
        # look at all data for this message tree
        df_message_tree = df.query(f"message_tree_id == '{message_tree_id}'").sort_values("created_date")

        # add tree level to df
        df_message_tree = add_tree_level(df_message_tree)

        # lets create a tree of message ids
        id_tree = Tree()
        # lets create a tree of message texts
        text_tree = Tree()
        # lets set a max char length for the text
        max_char_len = 100

        # iterate over rows in df_message_tree
        # Iterate over rows in df_message_tree
        for i, row in df_message_tree.iterrows():
            message_id = row["message_id"]
            parent_id = row["parent_id"]
            text = row["text"]
            text_short = text[:max_char_len] if len(text) > max_char_len else text
            text_short = text_short.replace("\n", " ")

            if parent_id is None:
                # Create the root node in id_tree and text_tree
                id_tree.create_node(message_id, message_id, data=row.to_dict())
                text_tree.create_node(message_id, message_id, data={"text": text_short})
            else:
                # For non-root nodes, get the parent text
                parent_text = (
                    df_message_tree.query(f"message_id == '{parent_id}'")["text"].values[0] if parent_id is not None else "ROOT"
                )
                parent_text_short = parent_text[:max_char_len] if len(parent_text) > max_char_len else parent_text
                parent_text_short = parent_text_short.replace("\n", " ")

                # Create a node in the id_tree and text_tree
                id_tree.create_node(message_id, message_id, parent=parent_id, data=row.to_dict())
                text_tree.create_node(message_id, message_id, parent=parent_id, data={"text": text_short})

        # Identify the root node for the current message tree
        root_node_id = df_message_tree[df_message_tree["parent_id"].isna()]["message_id"].values[0]
        # print(f"root_node: {root_node}")

        # Get the root node from the id_tree
        root_node = id_tree.get_node(root_node_id)
        # Traverse the tree and generate dialogs
        tree_dfs(id_tree, root_node, [], all_dialogs, to_add = True)
        # print(f"Number of dialogs: {len(all_dialogs)}")
    return all_dialogs



if __name__ == '__main__':
    ds = datasets.load_dataset(DATA)
    # validation split
    df = ds["validation"].to_pandas()
    dialogs = get_dialogs(df)
    print(f"Number of dialogs: {len(dialogs)}")
    
    # save train and test splits as pickle files
    with open("/home/bishals/external/Chat-AutoSuggest-Project/data/cOASST/test.pkl", "wb") as f:
        pkl.dump(dialogs, f)
        
    # train split
    df = ds["train"].to_pandas()
    dialogs = get_dialogs(df)
    print(f"Number of dialogs: {len(dialogs)}")
    
    with open("/home/bishals/external/Chat-AutoSuggest-Project/data/cOASST/train.pkl", "wb") as f:
        pkl.dump(dialogs, f)
        
    print("Done!")
             
    # for dialog in dialogs:
    #     print(dialog.format_dialog())
    #     print("===")
    #     break
    
