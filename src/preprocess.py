import json

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer


class MyDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


class DataProcessor:
    def __init__(self, config):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.bert_dir)

    def read_data(self, mode):
        if mode == "train":
            file_path = self.config.train_path
        elif mode == "dev":
            file_path = self.config.dev_path
        elif mode == "test":
            file_path = self.config.test_path
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        with open(file_path, "r", encoding="utf-8") as file:
            content = json.load(file)

        processed_dialogues = []
        for dialogue in tqdm(content, desc=f"Processing dialogues for {mode}"):
            processed_dialogues.append(self.parse_dialogue(dialogue))
        return processed_dialogues

    def parse_dialogue(self, dialogue):
        tokenized_sentences = []
        label_sentence_tokens = []
        target_indices = []
        target = dialogue["target"]
        speakers = dialogue["speakers"]

        for idx, sentence in enumerate(dialogue["sentences"]):
            # The dataset is Chinese, so the prompt template remains in Chinese.
            prompt = f"[CLS]在话语“{sentence}”中，用户{speakers[idx]}对[SEP]{target}[SEP]的立场为[MASK][SEP]"
            tokens = self.tokenizer.tokenize(prompt)
            tokenized_sentences.append(tokens)

            sep_indices = [token_index for token_index, token in enumerate(tokens) if token == "[SEP]"]
            target_indices.append([sep_indices[0] + 1, sep_indices[1]])

            if idx == len(dialogue["sentences"]) - 1:
                label_prompt = (
                    f"[CLS]在话语“{sentence}”中，用户{speakers[idx]}对[SEP]{target}[SEP]的立场为{dialogue['label']}[SEP]"
                )
                label_sentence_tokens.append(self.tokenizer.tokenize(label_prompt))

        dialogue["sentences"] = tokenized_sentences
        dialogue["label_sen"] = label_sentence_tokens
        dialogue["target_idx"] = target_indices
        return dialogue

    def transform_to_indices(self, data):
        indexed_samples = []
        for document in data:
            (
                sentences,
                speakers,
                label,
                target_idx,
                target,
                label_sen,
                doc_id,
            ) = (
                document["sentences"],
                document["speakers"],
                document["label"],
                document["target_idx"],
                document["target"],
                document["label_sen"],
                document["id"],
            )
            input_ids = list(map(self.tokenizer.convert_tokens_to_ids, sentences))
            input_masks = [[1] * len(sentence) for sentence in input_ids]
            input_segments = [[0] * len(sentence) for sentence in input_ids]
            input_ids_label = list(map(self.tokenizer.convert_tokens_to_ids, label_sen))
            input_masks_label = [[1] * len(sentence) for sentence in input_ids_label]
            input_segments_label = [[0] * len(sentence) for sentence in input_ids_label]
            indexed_samples.append(
                (
                    input_ids,
                    input_masks,
                    input_segments,
                    speakers,
                    label,
                    target_idx,
                    target,
                    input_ids_label,
                    input_masks_label,
                    input_segments_label,
                    doc_id,
                )
            )
        return indexed_samples

    def forward(self, mode):
        return self.transform_to_indices(self.read_data(mode))

    def collate_fn_new(self, batch):
        (
            input_ids,
            input_masks,
            input_segments,
            speakers,
            label,
            target_idx,
            target,
            input_ids_label,
            input_masks_label,
            input_segments_label,
            doc_id,
        ) = zip(*batch)

        dialogue_length = list(map(len, input_ids))
        start = 0
        dialogue_indices = []
        for length in dialogue_length:
            dialogue_indices.append([start, start + length])
            start += length

        max_token_len = max(len(sentence) for dialogue in input_ids for sentence in dialogue)
        pad_dialogue = lambda batch_input: [
            sentence + [0] * (max_token_len - len(sentence))
            for dialogue in batch_input
            for sentence in dialogue
        ]
        input_ids, input_masks, input_segments = map(
            pad_dialogue,
            [input_ids, input_masks, input_segments],
        )

        max_label_len = max(len(sentence) for dialogue in input_ids_label for sentence in dialogue)
        pad_label = lambda batch_input: [
            sentence + [0] * (max_label_len - len(sentence))
            for dialogue in batch_input
            for sentence in dialogue
        ]
        input_ids_label, input_masks_label, input_segments_label = map(
            pad_label,
            [input_ids_label, input_masks_label, input_segments_label],
        )

        return {
            "input_ids": torch.tensor(input_ids).to(self.config.device),
            "input_masks": torch.tensor(input_masks).to(self.config.device),
            "input_segments": torch.tensor(input_segments).to(self.config.device),
            "speakers": speakers,
            "label": torch.tensor(label).to(self.config.device),
            "dia_idx": dialogue_indices,
            "target_idx": target_idx,
            "target": target,
            "input_ids_label": torch.tensor(input_ids_label).to(self.config.device),
            "input_masks_label": torch.tensor(input_masks_label).to(self.config.device),
            "input_segments_label": torch.tensor(input_segments_label).to(self.config.device),
            "doc_id": doc_id,
        }

    def get_data(self):
        train_data = self.forward("train")
        dev_data = self.forward("dev")
        test_data = self.forward("test")

        if self.config.debug:
            train_data = train_data[:100]
            dev_data = dev_data[:100]
            test_data = test_data[:100]

        train_loader = DataLoader(
            MyDataset(train_data),
            batch_size=self.config.batchsize,
            shuffle=True,
            collate_fn=self.collate_fn_new,
        )
        dev_loader = DataLoader(
            MyDataset(dev_data),
            batch_size=self.config.batchsize,
            shuffle=False,
            collate_fn=self.collate_fn_new,
        )
        test_loader = DataLoader(
            MyDataset(test_data),
            batch_size=self.config.batchsize,
            shuffle=False,
            collate_fn=self.collate_fn_new,
        )
        return train_loader, dev_loader, test_loader
