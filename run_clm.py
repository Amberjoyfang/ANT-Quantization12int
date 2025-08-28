#!/usr/bin/env python
# coding=utf-8
# Copyright 2020 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Fine-tuning the library models for causal language modeling (GPT, GPT-2, CTRL, ...) on a text file or a dataset.

Here is the full list of checkpoints on the hub that can be fine-tuned by this script:
https://huggingface.co/models?filter=text-generation
"""
# You can also adapt this script on your own causal language modeling task. Pointers for this are left as comments.

import logging
import math
import os
os.environ["WANDB_DISABLED"] = "true"
import sys
from dataclasses import dataclass, field
from itertools import chain
from typing import Optional
import torch
from torch.utils.data import DataLoader 
import datasets
from datasets import load_dataset

import evaluate
import transformers
from transformers import (
    CONFIG_MAPPING,
    MODEL_FOR_CAUSAL_LM_MAPPING,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
    is_torch_tpu_available,
    set_seed,
)
from transformers.testing_utils import CaptureLogger
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils import check_min_version, send_example_telemetry
from transformers.utils.versions import require_version

sys.path.append("../antquant")
# sys.path.append("../antquant_new")
from quant_model import *
from quant_utils import *

# Will error if the minimal version of Transformers is not installed. Remove at your own risks.
# check_min_version("4.25.0.dev0")

require_version("datasets>=1.8.0", "To fix: pip install -r examples/pytorch/language-modeling/requirements.txt")

logger = logging.getLogger(__name__)


MODEL_CONFIG_CLASSES = list(MODEL_FOR_CAUSAL_LM_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)


@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune, or train from scratch.
    """

    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "The model checkpoint for weights initialization.Don't set if you want to train a model from scratch."
            )
        },
    )
    model_type: Optional[str] = field(
        default=None,
        metadata={"help": "If training from scratch, pass a model type from the list: " + ", ".join(MODEL_TYPES)},
    )
    config_overrides: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Override some existing default config settings when a model is trained from scratch. Example: "
                "n_embd=10,resid_pdrop=0.2,scale_attn_weights=false,summary_type=cls_index"
            )
        },
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Where do you want to store the pretrained models downloaded from huggingface.co"},
    )
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (can be a branch name, tag name or commit id)."},
    )
    use_auth_token: bool = field(
        default=False,
        metadata={
            "help": (
                "Will use the token generated when running `huggingface-cli login` (necessary to use this script "
                "with private models)."
            )
        },
    )

    def __post_init__(self):
        if self.config_overrides is not None and (self.config_name is not None or self.model_name_or_path is not None):
            raise ValueError(
                "--config_overrides can't be used in combination with --config_name or --model_name_or_path"
            )


@dataclass
class DataTrainingArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    """

    dataset_name: Optional[str] = field(
        default=None, metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    dataset_config_name: Optional[str] = field(
        default=None, metadata={"help": "The configuration name of the dataset to use (via the datasets library)."}
    )
    dataset_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to a dataset saved with `datasets.save_to_disk`."}
    )
    train_file: Optional[str] = field(default=None, metadata={"help": "The input training data file (a text file)."})
    validation_file: Optional[str] = field(
        default=None,
        metadata={"help": "An optional input evaluation data file to evaluate the perplexity on (a text file)."},
    )
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of training examples to this "
                "value if set."
            )
        },
    )
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of evaluation examples to this "
                "value if set."
            )
        },
    )

    block_size: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Optional input sequence length after tokenization. "
                "The training dataset will be truncated in block of this size for training. "
                "Default to the model max input length for single sentence inputs (take into account special tokens)."
            )
        },
    )
    overwrite_cache: bool = field(
        default=False, metadata={"help": "Overwrite the cached training and evaluation sets"}
    )
    validation_split_percentage: Optional[int] = field(
        default=5,
        metadata={
            "help": "The percentage of the train set used as validation set in case there's no validation split"
        },
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )
    keep_linebreaks: bool = field(
        default=True, metadata={"help": "Whether to keep line breaks when using TXT files or not."}
    )

    eval_subset: str = field(default='validation')
    stride: int = field(default=512)
    patience: int = field(default=None)
    prompt: str = field(default=None)

    eval_batch_size: Optional[int] = field(
        default=8,
        metadata={"help": "Evaluation batch size"},
    )

    train_batch_size: Optional[int] = field(
        default=8,
        metadata={"help": "Training batch size"},
    )

    def __post_init__(self):
        if (
            self.dataset_path is None
            and self.dataset_name is None
            and self.train_file is None
            and self.validation_file is None
        ):
            raise ValueError("Need either a dataset path, a dataset name or a training/validation file.")
        else:
            if self.train_file is not None:
                extension = self.train_file.split(".")[-1]
                assert extension in ["csv", "json", "txt"], "`train_file` should be a csv, a json or a txt file."
            if self.validation_file is not None:
                extension = self.validation_file.split(".")[-1]
                assert extension in ["csv", "json", "txt"], "`validation_file` should be a csv, a json or a txt file."

@dataclass
class QuantizeArguments:
    """
    Arguments for quantization.
    """

    mode: Optional[str] = field(
        default='source', metadata={"help": "quantizer mode"}
    )
    wbit: Optional[int] = field(
        default=8, metadata={"help": "weight bit width"}
    )
    abit: Optional[int] = field(
        default=8, metadata={"help": "activation bit width"}
    )
    percent: Optional[int] = field(
        default=100, metadata={"help": "percent"}
    )
    sigma: Optional[float] = field(
        default=0, metadata={"help": "percent"}
    )
    disable_quant: Optional[bool] = field(
        default=False, metadata={"help": "disable quant"}
    )
    disable_input_quantization: Optional[bool] = field(
        default=False, metadata={"help": "quant_input"}
    )
    search: Optional[bool] = field(
        default=False, metadata={"help": "search alpha"}
    )
    w_up: Optional[int] = field(
        default=150, metadata={"help": "weight search upper bound"}
    )
    a_up: Optional[int] = field(
        default=150, metadata={"help": "activation search upper bound"}
    )
    w_low: Optional[int] = field(
        default=75, metadata={"help": "weight search lower bound"}
    )
    a_low: Optional[int] = field(
        default=75, metadata={"help": "activation search lower bound"}
    )
    layer_8bit_n: Optional[int] = field(
        default=0, metadata={"help": "number of 8-bit layers"}
    )
    layer_8bit_l: Optional[str] = field(
        default=None, metadata={"help": "list of 8-bit layers"}
    )
    quantize_batch_size: Optional[int] = field(
        default=8, metadata={"help": "Batch Size of Quantization MSE Search"}
    )
    no_outlier: Optional[bool] = field(
        default=False, metadata={"help": "Use outlier mode or not"}
    )


def main():
    # See all possible arguments in src/transformers/training_args.py
    # or by passing the --help flag to this script.
    # We now keep distinct sets of args, for a cleaner separation of concerns.

    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments, QuantizeArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # If we pass only one argument to the script and it's the path to a json file,
        # let's parse it to get our arguments.
        model_args, data_args, training_args, quantizer_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args, quantizer_args = parser.parse_args_into_dataclasses()

    # Sending telemetry. Tracking the example usage helps us better allocate resources to maintain them. The
    # information sent is the one passed as arguments along with your Python/PyTorch versions.
    send_example_telemetry("run_clm", model_args, data_args)
    training_args.per_device_eval_batch_size = data_args.eval_batch_size
    training_args.per_device_train_batch_size = data_args.train_batch_size
    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # training_args.local_rank = 0
    if training_args.local_rank == -1 or training_args.no_cuda:
        device = torch.device(
            "cuda" if torch.cuda.is_available() and not training_args.no_cuda else "cpu")
        n_gpu = torch.cuda.device_count()
    else:
        torch.cuda.set_device(training_args.local_rank)
        device = torch.device("cuda", training_args.local_rank)
        n_gpu = 1
        # Initializes the distributed backend which will take care of
        # sychronizing nodes/GPUs.
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend='nccl')
    # Log on each process the small summary:
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f"distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Training/evaluation parameters {training_args}")

    # Detecting last checkpoint.
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError(
                f"Output directory ({training_args.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )

    # Set seed before initializing model.
    set_seed(training_args.seed)

    # Get the datasets
    if  data_args.dataset_path is not None:
        loaded_data = datasets.load_from_disk(data_args.dataset_path)
    # --- 从这里开始是最终的、完全正确的代码 ---
        if not isinstance(loaded_data, datasets.DatasetDict):
        # 如果加载回来的是单个数据集，我们就认为它是训练集，并从中拆分出验证集
            logger.warning("Loaded a single dataset from disk. Assuming it's the training set and creating a validation split.")
            split_dataset = loaded_data.train_test_split(
            test_size=(data_args.validation_split_percentage / 100.0),  # <-- 这是修改点
            seed=training_args.seed
        )
            raw_datasets = datasets.DatasetDict({
            "train": split_dataset["train"],
            "validation": split_dataset["test"],
        })
        else:
        # 如果加载回来的是数据集字典，就检查里面有没有 'validation'
              raw_datasets = loaded_data
        if "validation" not in raw_datasets.keys():
              logger.warning("Validation split not found. Creating a validation split from the training set.")
              split_dataset = raw_datasets["train"].train_test_split(
                test_size=(data_args.validation_split_percentage / 100.0),  # <-- 这是修改点
                seed=training_args.seed
            )
              raw_datasets["train"] = split_dataset["train"]
              raw_datasets["validation"] = split_dataset["test"]
    
    elif data_args.dataset_name is not None:
        raw_datasets = load_dataset(
            data_args.dataset_name,
            data_args.dataset_config_name,
            cache_dir=model_args.cache_dir,
            use_auth_token=True if model_args.use_auth_token else None,
        )
        if "validation" not in raw_datasets.keys():
            raw_datasets["validation"] = load_dataset(
                data_args.dataset_name,
                data_args.dataset_config_name,
                split=f"train[:{data_args.validation_split_percentage}%]",
                cache_dir=model_args.cache_dir,
                use_auth_token=True if model_args.use_auth_token else None,
            )
            raw_datasets["train"] = load_dataset(
                data_args.dataset_name,
                data_args.dataset_config_name,
                split=f"train[{data_args.validation_split_percentage}%:]",
                cache_dir=model_args.cache_dir,
                use_auth_token=True if model_args.use_auth_token else None,
            )
    else:
        data_files = {}
        dataset_args = {}
        if data_args.train_file is not None:
            data_files["train"] = data_args.train_file
        if data_args.validation_file is not None:
            data_files["validation"] = data_args.validation_file
        extension = (
            data_args.train_file.split(".")[-1]
            if data_args.train_file is not None
            else data_args.validation_file.split(".")[-1]
        )
        if extension == "txt":
            extension = "text"
            dataset_args["keep_linebreaks"] = data_args.keep_linebreaks
        raw_datasets = load_dataset(
            extension,
            data_files=data_files,
            cache_dir=model_args.cache_dir,
            use_auth_token=True if model_args.use_auth_token else None,
            **dataset_args,
        )
        if "validation" not in raw_datasets.keys():
            raw_datasets["validation"] = load_dataset(
                extension,
                data_files=data_files,
                split=f"train[:{data_args.validation_split_percentage}%]",
                cache_dir=model_args.cache_dir,
                use_auth_token=True if model_args.use_auth_token else None,
                **dataset_args,
            )
            raw_datasets["train"] = load_dataset(
                extension,
                data_files=data_files,
                split=f"train[{data_args.validation_split_percentage}%:]",
                cache_dir=model_args.cache_dir,
                use_auth_token=True if model_args.use_auth_token else None,
                **dataset_args,
            )

    # Unify DatasetDict trimming after any loading path
    from datasets import DatasetDict
    if (
        isinstance(raw_datasets, DatasetDict)
        and 'train' in raw_datasets
        and not training_args.do_train
        and quantizer_args.mode == 'base'  # <-- ★★★ 这是关键的新增条件 ★★★
    ):
        logger.info("Neither training nor quantization calibration is enabled. Discarding the training set.")
        del raw_datasets['train']

    # Load pretrained model and tokenizer
    config_kwargs = {
        "cache_dir": model_args.cache_dir,
        "revision": model_args.model_revision,
        "use_auth_token": True if model_args.use_auth_token else None,
    }

    # Robust config loading: try AutoConfig; on KeyError fallback to model-first
    config = None
    if model_args.config_name:
        try:
            config = AutoConfig.from_pretrained(
                model_args.config_name,
                **config_kwargs,
                trust_remote_code=True,
            )
        except KeyError:
            config = None
    elif model_args.model_name_or_path:
        try:
            config = AutoConfig.from_pretrained(
                model_args.model_name_or_path,
                **config_kwargs,
                trust_remote_code=True,
            )
        except KeyError:
            config = None
    else:
        config = CONFIG_MAPPING[model_args.model_type]()
        logger.warning("You are instantiating a new config instance from scratch.")
        if model_args.config_overrides is not None:
            logger.info(f"Overriding config: {model_args.config_overrides}")
            config.update_from_string(model_args.config_overrides)
            logger.info(f"New config: {config}")

    tokenizer_kwargs = {
        "cache_dir": model_args.cache_dir,
        "use_fast": model_args.use_fast_tokenizer,
        "revision": model_args.model_revision,
        "use_auth_token": True if model_args.use_auth_token else None,
    }

    # Tokenizer (with Fast->Slow fallback)
    def _load_tokenizer_with_fallback(name_or_path: str):
        # 1) 正常尝试（可能要求 Fast）
        try:
            return AutoTokenizer.from_pretrained(
                name_or_path,
                **tokenizer_kwargs,
                trust_remote_code=True,
            )
        except Exception as e1:
            msg1 = str(e1)

        # 2) 回退：强制 use_fast=False 再试
        try:
            tk_fallback = dict(tokenizer_kwargs)
            tk_fallback["use_fast"] = False
            return AutoTokenizer.from_pretrained(
                name_or_path,
                **tk_fallback,
                trust_remote_code=True,
            )
        except Exception as e2:
            msg2 = str(e2)

        # 3) 仍失败且提示 LlamaTokenizerFast 不存在：强制用慢版 LlamaTokenizer
        try:
            if ("LlamaTokenizerFast" in msg1) or ("LlamaTokenizerFast" in msg2):
                # 延迟导入，避免环境里没有该类时报错影响上面的路径
                from transformers import LlamaTokenizer
                return LlamaTokenizer.from_pretrained(
                    name_or_path,
                    cache_dir=tokenizer_kwargs.get("cache_dir", None),
                    revision=tokenizer_kwargs.get("revision", None),
                    use_auth_token=tokenizer_kwargs.get("use_auth_token", None),
                    trust_remote_code=True,
                )
        except Exception as e3:
            # 把三次尝试的错误链起来，方便你定位
            raise RuntimeError(
                "Failed to load tokenizer. Tried: AutoTokenizer (fast), AutoTokenizer (slow), LlamaTokenizer (slow). "
                f"\nFirst error: {msg1}\nSecond error: {msg2}\nThird error: {str(e3)}"
            )

        # 其它情况直接抛出更明确的错误信息
        raise RuntimeError(
            "Failed to load tokenizer with both fast and slow paths. "
            f"\nFirst error: {msg1}\nSecond error: {msg2}"
        )

    if model_args.tokenizer_name:
        tokenizer = _load_tokenizer_with_fallback(model_args.tokenizer_name)
    elif model_args.model_name_or_path:
        tokenizer = _load_tokenizer_with_fallback(model_args.model_name_or_path)
    else:
        raise ValueError(
            "You are instantiating a new tokenizer from scratch. This is not supported by this script."
            "You can do it from another script, save it, and load it from here, using --tokenizer_name."
        )

    # Model (fallback: if config couldn't be loaded, load model first then take model.config)
    if model_args.model_name_or_path:
        if config is None:
            model = AutoModelForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                from_tf=bool(".ckpt" in model_args.model_name_or_path),
                cache_dir=model_args.cache_dir,
                revision=model_args.model_revision,
                use_auth_token=True if model_args.use_auth_token else None,
                trust_remote_code=True,
            )
            config = model.config
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                from_tf=bool(".ckpt" in model_args.model_name_or_path),
                config=config,
                cache_dir=model_args.cache_dir,
                revision=model_args.model_revision,
                use_auth_token=True if model_args.use_auth_token else None,
                trust_remote_code=True,
            )
    else:
        model = AutoModelForCausalLM.from_config(config)
        n_params = sum(dict((p.data_ptr(), p.numel()) for p in model.parameters()).values())
        logger.info(f"Training new model from scratch - Total size={n_params/2**20:.2f}M params")

    # Resize embeddings if needed
    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer))


    # Preprocessing the datasets.
    if training_args.do_train:
        column_names = raw_datasets["train"].column_names
    else:
        column_names = raw_datasets["validation"].column_names

    # 自动检测是否是预处理好的数据
    is_pretokenized = "input_ids" in column_names

    if is_pretokenized:
        logger.warning("Pre-tokenized dataset detected (found 'input_ids' column). Skipping tokenization and grouping.")

        # 如果没有 'labels' 列，就从 'input_ids' 复制一份
        if "labels" not in column_names:
            def add_labels(examples):
                examples["labels"] = examples["input_ids"].copy()
                return examples

            lm_datasets = raw_datasets.map(
                add_labels,
                batched=True,
                num_proc=data_args.preprocessing_num_workers,
                load_from_cache_file=not data_args.overwrite_cache,
                desc="Adding labels to pre-tokenized dataset",
            )
        else:
            lm_datasets = raw_datasets
    else:
        # 如果是原始文本数据，执行原始的 tokenization 和 grouping 流程
        logger.info("Raw text dataset detected. Running tokenization and grouping...")
        text_column_name = "text" if "text" in column_names else column_names[0]
        tok_logger = transformers.utils.logging.get_logger("transformers.tokenization_utils_base")

    def tokenize_function(examples):
        with CaptureLogger(tok_logger) as cl:
            output = tokenizer(examples[text_column_name])
        if "Token indices sequence length is longer than the" in cl.out:
            tok_logger.warning(
                "^^^^^^^^^^^^^^^^ Please ignore the warning above - this long input will be chunked into smaller bits"
                " before being passed to the model."
            )
        return output

    with training_args.main_process_first(desc="dataset map tokenization"):
        tokenized_datasets = raw_datasets.map(
            tokenize_function,
            batched=True,
            num_proc=data_args.preprocessing_num_workers,
            remove_columns=column_names,
            load_from_cache_file=not data_args.overwrite_cache,
            desc="Running tokenizer on dataset",
        )

    if data_args.block_size is None:
        block_size = tokenizer.model_max_length
        if block_size > 1024:
            logger.warning(
                f"The tokenizer picked seems to have a very large `model_max_length` ({tokenizer.model_max_length}). "
                "Picking 1024 instead. You can change that default value by passing --block_size xxx."
            )
            block_size = 1024
    else:
        if data_args.block_size > tokenizer.model_max_length:
            logger.warning(
                f"The block_size passed ({data_args.block_size}) is larger than the maximum length for the model"
                f"({tokenizer.model_max_length}). Using block_size={tokenizer.model_max_length}."
            )
        block_size = min(data_args.block_size, tokenizer.model_max_length)

    def group_texts(examples):
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        if total_length >= block_size:
            total_length = (total_length // block_size) * block_size
        result = {
            k: [t[i: i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    with training_args.main_process_first(desc="grouping texts together"):
        lm_datasets = tokenized_datasets.map(
            group_texts,
            batched=True,
            num_proc=data_args.preprocessing_num_workers,
            load_from_cache_file=not data_args.overwrite_cache,
            desc=f"Grouping texts in chunks of {block_size}",
        )


    if training_args.do_train:
        if "train" not in tokenized_datasets:
            raise ValueError("--do_train requires a train dataset")
        train_dataset = lm_datasets["train"]
        if data_args.max_train_samples is not None:
            max_train_samples = min(len(train_dataset), data_args.max_train_samples)
            train_dataset = train_dataset.select(range(max_train_samples))

    if training_args.do_eval:
        if "validation" not in tokenized_datasets:
            raise ValueError("--do_eval requires a validation dataset")
        eval_dataset = lm_datasets["validation"]
        if data_args.max_eval_samples is not None:
            max_eval_samples = min(len(eval_dataset), data_args.max_eval_samples)
            eval_dataset = eval_dataset.select(range(max_eval_samples))

        #def preprocess_logits_for_metrics(logits, labels):
            #if isinstance(logits, tuple):
                #logits = logits[0]
            #return logits.argmax(dim=-1)

        #metric = evaluate.load("accuracy")

        # def compute_metrics(eval_preds):
        #     preds, labels = eval_preds
        #     labels = labels[:, 1:].reshape(-1)
        #     preds = preds[:, :-1].reshape(-1)
        #     return metric.compute(predictions=preds, references=labels)

    # Set Quantizer
    if not quantizer_args.mode == 'base':
        set_quantizer(quantizer_args)
        model = quantize_model(model)
        if not quantizer_args.disable_quant and quantizer_args.mode != 'source':
            enable_quantization(model)
        else:
            disable_quantization(model)
        if quantizer_args.disable_input_quantization:
            disable_input_quantization(model)

    # ======================================================================= #
    # |           ★★★ 这是新增的、独立的、正确的校准流程 ★★★            | #
    # ======================================================================= #
    if training_args.do_eval and (not quantizer_args.mode == 'base'):
        logger.info("*** Calibrating Quantization Parameters ***")
        model.to(training_args.device)

        # 1. 准备校准数据加载器 (从训练集中取样)
        if "train" not in lm_datasets:
            raise ValueError("Quantization calibration requires a training dataset.")

        # 使用 default_data_collator 来处理批次
        calibration_dataloader = DataLoader(
            lm_datasets["train"],
            batch_size=quantizer_args.quantize_batch_size,
            collate_fn=default_data_collator,
            shuffle=True, # 随机打乱以获得更好的分布
        )

        calibration_steps = 16 # 使用 16 个批次进行校准，可以根据需要调整

        # 2. 迭代校准数据，喂给模型
        model.eval() # 确保模型在评估模式
        logger.info(f"Using {calibration_steps} steps for calibration with batch size {quantizer_args.quantize_batch_size}...")

        for i, batch in enumerate(calibration_dataloader):
            if i >= calibration_steps:
                break
            batch = {k: v.to(training_args.device) for k, v in batch.items()}
            # 将数据移动到正确的设备
            batch = {k: v.to(training_args.device) for k, v in batch.items()}
            batch.pop("labels", None)
            try:
                with torch.no_grad():
                    model(**batch)
            except torch.cuda.OutOfMemoryError:
                logger.error("OutOfMemoryError during calibration. Try reducing quantize_batch_size.")
                raise

        logger.info("Quantization calibration finished.")
    # ======================================================================= #

    # Initialize our Trainer
    trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset if training_args.do_train else None,
    eval_dataset=eval_dataset if training_args.do_eval else None,
    tokenizer=tokenizer,
    # Data collator will default to DataCollatorWithPadding, so we change it.
    data_collator=default_data_collator,
    compute_metrics=None, # <--- 设置为 None
    preprocess_logits_for_metrics=None, # <--- 设置为 None
)

    # Training
    if training_args.do_train:
        checkpoint = None
        if training_args.resume_from_checkpoint is not None:
            checkpoint = training_args.resume_from_checkpoint
        elif last_checkpoint is not None:
            checkpoint = last_checkpoint
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model()

        metrics = train_result.metrics

        max_train_samples = (
            data_args.max_train_samples if data_args.max_train_samples is not None else len(train_dataset)
        )
        metrics["train_samples"] = min(max_train_samples, len(train_dataset))

        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

    # Evaluation
    if training_args.do_eval:
        logger.info("*** Evaluate ***")

        metrics = trainer.evaluate()

        max_eval_samples = data_args.max_eval_samples if data_args.max_eval_samples is not None else len(eval_dataset)
        metrics["eval_samples"] = min(max_eval_samples, len(eval_dataset))
        try:
            perplexity = math.exp(metrics["eval_loss"])
        except OverflowError:
            perplexity = float("inf")
        metrics["perplexity"] = perplexity

        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    kwargs = {"finetuned_from": model_args.model_name_or_path, "tasks": "text-generation"}
    if data_args.dataset_name is not None:
        kwargs["dataset_tags"] = data_args.dataset_name
        if data_args.dataset_config_name is not None:
            kwargs["dataset_args"] = data_args.dataset_config_name
            kwargs["dataset"] = f"{data_args.dataset_name} {data_args.dataset_config_name}"
        else:
            kwargs["dataset"] = data_args.dataset_name

    if training_args.push_to_hub:
        trainer.push_to_hub(**kwargs)
    else:
        trainer.create_model_card(**kwargs)


def _mp_fn(index):
    # For xla_spawn (TPUs)
    main()


if __name__ == "__main__":
    main()