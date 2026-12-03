### code to finetune NLLB 3.3B
def run_nllb_3_3b_finetune(
    dataset_file: str = "finetune_dataset.jsonl",
    model_name: str = "facebook/nllb-200-3.3B",
    model_path: str = "/dev/shm/nllb_3.3b_model",
    output_dir: str = "/dev/shm/nllb_3.3b_output",
    translations_dir: str = "/dev/shm/nllb_3.3b_translations",
    max_source_len: int = 256,
    max_target_len: int = 256,
    batch_size: int = 4,
    grad_accum_steps: int = 8,
    lr: float = 3e-4,
    epochs: int = 3,
    subset_ratio: float = 0.2,
    warmup_ratio: float = 0.1,
    save_steps: int = 1000,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    src_lang_map: dict = None,
    tgt_lang_map: dict = None,
):
    """
    Function to run finetuning of the NLLB 3.3B model
    """
    import warnings
    warnings.filterwarnings("ignore")
    import os
    os.environ["PYTHONWARNINGS"] = "ignore"

    # HF Cache Setup
    HF_CACHE = "/dev/shm/hf_cache"
    os.environ["HF_HOME"] = HF_CACHE
    os.environ["TRANSFORMERS_CACHE"] = f"{HF_CACHE}/transformers"
    os.environ["HF_DATASETS_CACHE"] = f"{HF_CACHE}/datasets"
    os.environ["HF_EVALUATE_CACHE"] = f"{HF_CACHE}/evaluate"

    for path in [
        os.environ["TRANSFORMERS_CACHE"],
        os.environ["HF_DATASETS_CACHE"],
        os.environ["HF_EVALUATE_CACHE"],
        f"{HF_CACHE}/model_offload",
    ]:
        os.makedirs(path, exist_ok=True)

    # Imports
    import json
    import random
    import time
    import glob
    import shutil
    import torch
    from datasets import Dataset
    from torch.utils.data import DataLoader
    from transformers import (
        AutoTokenizer,
        AutoModelForSeq2SeqLM,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        get_scheduler,
    )
    from torch.optim import AdamW
    from huggingface_hub import snapshot_download
    from peft import (
        LoraConfig,
        get_peft_model,
        TaskType,
        prepare_model_for_kbit_training,
        PeftModel,
    )

    # GPU optimizations
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if src_lang_map is None:
        src_lang_map = {"en": "eng_Latn", "fr": "fra_Latn", "ar": "arb_Arab"}
    if tgt_lang_map is None:
        tgt_lang_map = src_lang_map

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(translations_dir, exist_ok=True)

    # =========================================================
    # LOAD MODEL
    # =========================================================
    print("\n" + "=" * 60)
    print("🚀 LOADING NLLB-3.3B")
    print("=" * 60)

    if not os.path.exists(model_path) or len(os.listdir(model_path)) < 5:
        print("📥 Downloading model...")
        snapshot_download(
            repo_id=model_name,
            local_dir=model_path,
            local_dir_use_symlinks=False,
            resume_download=True,
        )

    print("\n📚 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token

    print("\n⚙️  Loading model with 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    # =========================================================
    # CHECK FOR EXISTING CHECKPOINTS
    # =========================================================
    checkpoint_dirs = glob.glob(f"{output_dir}/checkpoint-*")
    resume_checkpoint = None

    if checkpoint_dirs:
        checkpoint_dirs.sort(key=lambda x: int(x.split("-")[-1]))
        resume_checkpoint = checkpoint_dirs[-1]
        print("\n" + "=" * 60)
        print(f"📂 FOUND EXISTING CHECKPOINT: {resume_checkpoint}")
        print("=" * 60)

    # =========================================================
    # LORA SETUP
    # =========================================================
    print("\n🎯 Setting up LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "wi", "wo"],
        bias="none",
    )

    if resume_checkpoint:
        print("✅ Loading LoRA adapters from checkpoint...")
        model = PeftModel.from_pretrained(model, resume_checkpoint, is_trainable=True)
        for name, param in model.named_parameters():
            if "lora" in name.lower():
                param.requires_grad = True
    else:
        print("✅ Initializing new LoRA adapters...")
        model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()

    # =========================================================
    # LOAD DATA (SINGLE JSONL FILE)
    # =========================================================
    print("\n" + "=" * 60)
    print("📂 LOADING DATA")
    print("=" * 60)

    def load_jsonl(path):
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data.append(json.loads(line))
        return data

    train_data = load_jsonl(dataset_file)
    print(f"✅ Train: {len(train_data):,} samples")

    # =========================================================
    # GRADIENT FIXES
    # =========================================================
    print("\n🔧 Applying gradient fixes...")

    model.enable_input_require_grads()

    def make_inputs_require_grad(module, input, output):
        try:
            output.requires_grad_(True)
        except Exception:
            pass

    model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    if model.get_output_embeddings() is not None:
        model.get_output_embeddings().register_forward_hook(make_inputs_require_grad)

    if hasattr(model, "base_model"):
        model.base_model.get_input_embeddings().register_forward_hook(
            make_inputs_require_grad
        )

    model.train()
    print("✅ Gradient hooks applied")

    # =========================================================
    # OPTIMIZER & SCHEDULER SETUP
    # =========================================================
    print("\n🔧 Setting up optimizer and scheduler...")

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        eps=1e-8,
    )

    subset_size = max(1, int(len(train_data) * subset_ratio))
    steps_per_epoch = max(1, subset_size // (batch_size * grad_accum_steps))
    total_steps = steps_per_epoch * epochs

    print(f"📊 Training samples per epoch: {subset_size:,}")
    print(f"📊 Steps per epoch: {steps_per_epoch:,}")
    print(f"📊 Total training steps: {total_steps:,}")

    scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=int(warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
    )

    # =========================================================
    # CALCULATE STARTING POINT FROM CHECKPOINT
    # =========================================================
    global_step = 0
    start_epoch = 0

    if resume_checkpoint:
        global_step = int(resume_checkpoint.split("-")[-1])
        start_epoch = global_step // steps_per_epoch
        print(f"\n✅ Resuming from step: {global_step:,}")
        print(f"✅ Starting from epoch: {start_epoch + 1}")

        for _ in range(global_step):
            scheduler.step()
        print(f"✅ Scheduler synced to step {global_step:,}")

    # =========================================================
    # TRAINING LOOP
    # =========================================================
    print("\n" + "=" * 60)
    print("🔥 STARTING TRAINING LOOP")
    print("=" * 60)

    training_start = time.time()

    for epoch in range(start_epoch, epochs):
        print("\n" + "=" * 60)
        print(f"📅 EPOCH {epoch + 1}/{epochs}")
        print("=" * 60)

        # Sample a subset each epoch (as in your original script)
        sampled = []
        if subset_size > len(train_data):
            current_sample = train_data
        else:
            current_sample = random.sample(train_data, subset_size)

        for item in current_sample:
            if (
                item.get("source_text")
                and item.get("target_text")
                and item.get("source_language") in src_lang_map
                and item.get("target_language") in tgt_lang_map
            ):
                tokenizer.src_lang = src_lang_map[item["source_language"]]

                model_inputs = tokenizer(
                    item["source_text"],
                    truncation=True,
                    max_length=max_source_len,
                )

                labels = tokenizer(
                    item["target_text"],
                    truncation=True,
                    max_length=max_target_len - 1,
                )

                tgt_lang_id = tokenizer.convert_tokens_to_ids(
                    tgt_lang_map[item["target_language"]]
                )

                sampled.append(
                    {
                        "input_ids": model_inputs["input_ids"],
                        "attention_mask": model_inputs.get(
                            "attention_mask",
                            [1] * len(model_inputs["input_ids"]),
                        ),
                        "labels": [tgt_lang_id] + labels["input_ids"],
                    }
                )

        train_ds = Dataset.from_list(sampled)
        print(f"✅ Dataset ready: {len(train_ds):,} samples")

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=data_collator,
            num_workers=2,
            pin_memory=True,
        )

        optimizer.zero_grad()
        epoch_loss = 0.0

        for step, batch in enumerate(train_loader):
            try:
                batch = {k: v.to(device) for k, v in batch.items()}

                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    outputs = model(**batch)
                    loss = outputs.loss / grad_accum_steps

                loss.backward()
                epoch_loss += loss.item() * grad_accum_steps

                if (step + 1) % grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                if step % 50 == 0:
                    torch.cuda.empty_cache()
                    import gc
                    gc.collect()

                if global_step % 100 == 0 and global_step > 0:
                    lr_now = scheduler.get_last_lr()[0]
                    avg_loss = epoch_loss / (step + 1)
                    print(
                        f"Step {global_step:7,d} | Loss: {avg_loss:.4f} | LR: {lr_now:.2e}"
                    )

                if (
                    global_step % save_steps == 0
                    and (step + 1) % grad_accum_steps == 0
                    and global_step > 0
                ):
                    ckpt_path = f"{output_dir}/checkpoint-{global_step}"
                    model.save_pretrained(ckpt_path)
                    tokenizer.save_pretrained(ckpt_path)
                    print(f"💾 Checkpoint saved → {ckpt_path}")

                    all_checkpoints = sorted(
                        glob.glob(f"{output_dir}/checkpoint-*"),
                        key=lambda x: int(x.split("-")[-1]),
                    )
                    if len(all_checkpoints) > 3:
                        for old_ckpt in all_checkpoints[:-3]:
                            shutil.rmtree(old_ckpt)
                            print(f"🗑️  Removed old checkpoint: {old_ckpt}")

                    torch.cuda.empty_cache()

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(
                        f"⚠️  OOM at step {global_step}, clearing cache and continuing..."
                    )
                    torch.cuda.empty_cache()
                    import gc
                    gc.collect()
                    continue
                else:
                    raise e

        print(
            f"✅ Epoch {epoch + 1} done | Avg loss: {epoch_loss / len(train_loader):.4f}"
        )

    # =========================================================
    # FINAL SAVE
    # =========================================================
    final_path = f"{output_dir}/final_model"
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)

    print("\n" + "=" * 60)
    print("🎉 TRAINING COMPLETE!")
    print(f"⏱️  Total time: {(time.time() - training_start) / 3600:.2f} hours")
    print(f"📁 Final model: {final_path}")
    print(f"📊 Final step: {global_step:,}")
    print("\n⚠️  FILES IN /dev/shm - COPY TO PERMANENT STORAGE!")
    print(f"   cp -r {output_dir} /your/permanent/location/")
    print("=" * 60)

    return final_path



### code to finetune NLLB 1.3B
def run_nllb_1_3b_finetune(
    train_file: str = "/dev/shm/chunks/train.jsonl",
    model_name: str = "facebook/nllb-200-1.3B",
    model_path: str = "/dev/shm/nllb_model",
    output_dir: str = "/dev/shm/nllb_qlora_output",
    translations_dir: str = "/dev/shm/nllb_translations",
):
    import contextlib
    import warnings
    warnings.filterwarnings("ignore")

    import os
    os.environ["PYTHONWARNINGS"] = "ignore"

    # HF Cache Setup
    HF_CACHE = "/dev/shm/hf_cache"
    os.environ["HF_HOME"] = HF_CACHE
    os.environ["TRANSFORMERS_CACHE"] = f"{HF_CACHE}/transformers"
    os.environ["HF_DATASETS_CACHE"] = f"{HF_CACHE}/datasets"
    os.environ["HF_EVALUATE_CACHE"] = f"{HF_CACHE}/evaluate"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    for path in [
        os.environ["TRANSFORMERS_CACHE"],
        os.environ["HF_DATASETS_CACHE"],
        os.environ["HF_EVALUATE_CACHE"],
        f"{HF_CACHE}/model_offload",
        model_path,
    ]:
        os.makedirs(path, exist_ok=True)

    # Install safetensors
    try:
        import safetensors  # noqa: F401
    except ImportError:
        import subprocess
        subprocess.run(["pip", "install", "-q", "safetensors"], check=True)
        import safetensors  # noqa: F401

    # Imports
    import json
    import random
    import torch
    import evaluate
    from datasets import Dataset
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, BitsAndBytesConfig
    from huggingface_hub import snapshot_download
    from peft import (
        LoraConfig,
        get_peft_model,
        TaskType,
        prepare_model_for_kbit_training,
    )

    # H100 optimizations
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    USE_BF16 = torch.cuda.is_available()
    DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # Config
    MODEL_NAME = model_name
    MODEL_PATH = model_path
    OUTPUT_DIR = output_dir
    TRANSLATIONS_DIR = translations_dir

    TRAIN_FILE = train_file

    MAX_SOURCE_LEN = 256
    MAX_TARGET_LEN = 256

    # Hyperparameters
    BATCH_SIZE = 16
    GRAD_ACCUM_STEPS = 4
    EFFECTIVE_BATCH_SIZE = BATCH_SIZE * GRAD_ACCUM_STEPS

    LR = 5e-4
    WARMUP_STEPS = 2000
    EPOCHS = 15
    SUBSET_RATIO = 0.7

    LR_SCHEDULER_TYPE = "cosine"
    WEIGHT_DECAY = 0.01

    SRC_LANG_MAP = {"en": "eng_Latn", "fr": "fra_Latn", "ar": "arb_Arab"}
    TGT_LANG = SRC_LANG_MAP

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TRANSLATIONS_DIR, exist_ok=True)

    # Download model if needed
    if not os.path.exists(MODEL_PATH) or len(os.listdir(MODEL_PATH)) < 5:
        snapshot_download(
            repo_id=MODEL_NAME,
            local_dir=MODEL_PATH,
            local_dir_use_symlinks=False,
            resume_download=True,
        )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token

    # Load model with quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=DTYPE,
    )

    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    # LoRA setup
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)

    # Preprocessing function (original version, kept)
    def preprocess(example):
        src_lang = SRC_LANG_MAP[example["source_language"]]
        tgt_lang = TGT_LANG[example["target_language"]]
        tokenizer.src_lang = src_lang

        inputs = tokenizer(
            example["source_text"],
            truncation=True,
            max_length=MAX_SOURCE_LEN,
        )

        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                example["target_text"],
                truncation=True,
                max_length=MAX_TARGET_LEN,
            )

        inputs["labels"] = labels["input_ids"]
        inputs["forced_bos_token_id"] = tokenizer.convert_tokens_to_ids(tgt_lang)
        return inputs

    # Load metrics
    bleu = evaluate.load("sacrebleu")
    meteor = evaluate.load("meteor")
    ter = evaluate.load("ter")
    chrf = evaluate.load("chrf")
    comet = evaluate.load("comet")

    def compute_metrics(preds, refs, srcs):
        return {
            "BLEU": bleu.compute(
                predictions=preds, references=[[r] for r in refs]
            )["score"],
            "METEOR": meteor.compute(predictions=preds, references=refs)["meteor"],
            "TER": ter.compute(
                predictions=preds, references=[[r] for r in refs]
            )["score"],
            "chrF++": chrf.compute(
                predictions=preds, references=[[r] for r in refs], word_order=2
            )["score"],
            "COMET": comet.compute(
                predictions=preds, references=refs, sources=srcs
            )["mean_score"],
        }

    # Clear IPython output if available
    try:
        from IPython.display import clear_output
        clear_output(wait=True)
    except Exception:
        pass

    # Summary
    print("=" * 60)
    print("✅ SETUP COMPLETE - OPTIMIZED FOR H100!")
    print("=" * 60)
    model.print_trainable_parameters()
    print("=" * 60)
    print(f"📊 PyTorch: {torch.__version__}")
    print(f"📊 Model: {MODEL_NAME}")
    print(f"📊 Device: {DEVICE}")
    print(f"📊 Precision: {DTYPE}")
    print(f"📊 Output: {OUTPUT_DIR}")
    print("=" * 60)
    print("⚙️  TRAINING HYPERPARAMETERS")
    print("=" * 60)
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Gradient accumulation: {GRAD_ACCUM_STEPS}")
    print(f"Effective batch size: {EFFECTIVE_BATCH_SIZE}")
    print(f"Learning rate: {LR}")
    print(f"Warmup steps: {WARMUP_STEPS}")
    print(f"LR scheduler: {LR_SCHEDULER_TYPE}")
    print(f"Weight decay: {WEIGHT_DECAY}")
    print(f"Epochs: {EPOCHS}")
    print(f"Subset ratio: {SUBSET_RATIO}")
    print("=" * 60)
    print(f"🎯 Expected training steps: ~{int(EPOCHS / SUBSET_RATIO * 1000)}")
    print("=" * 60)

    # Memory monitor
    def print_gpu_memory():
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0) / 1e9
            reserved = torch.cuda.memory_reserved(0) / 1e9
            print(
                f"💾 GPU Memory - Allocated: {allocated:.2f}GB | Reserved: {reserved:.2f}GB"
            )

    print_gpu_memory()
    print("=" * 60)

    # =========================================================
    # TRAINING SCRIPT FOR NLLB QLoRA (NO VALIDATION)
    # =========================================================
    import time
    from datetime import datetime
    from torch.utils.data import DataLoader
    from transformers import DataCollatorForSeq2Seq, get_scheduler
    from torch.optim import AdamW

    print("=" * 60)
    print("🚀 STARTING TRAINING")
    print("=" * 60)

    WARMUP_RATIO = 0.1
    SAVE_STEPS = 1000

    print(f"Batch size: {BATCH_SIZE}")
    print(f"Gradient accumulation: {GRAD_ACCUM_STEPS}")
    print(f"Effective batch size: {BATCH_SIZE * GRAD_ACCUM_STEPS}")
    print(f"Learning rate: {LR}")
    print(f"Epochs: {EPOCHS}")
    print(f"Subset ratio: {SUBSET_RATIO}")

    # =========================================================
    # LOAD DATA
    # =========================================================
    def load_jsonl(path):
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                data.append(json.loads(line))
        return data

    print("\n📂 Loading datasets...")
    train_data = load_jsonl(TRAIN_FILE)

    print(f"✅ Train: {len(train_data)} samples")
    

    # =========================================================
    # SAVE TRANSLATIONS
    # =========================================================
    def save_translations(preds, refs, srcs, split, step):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"{TRANSLATIONS_DIR}/{split}_step{step}_{ts}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for s, p, r in zip(srcs, preds, refs):
                json.dump(
                    {"source": s, "prediction": p, "reference": r},
                    f,
                    ensure_ascii=False,
                )
                f.write("\n")
        print(f"💾 Saved translations → {path}")

    # =========================================================
    # OPTIMIZER & SCHEDULER
    # =========================================================
    print("\n🔧 Setting up optimizer and scheduler...")

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )

    subset_size = int(len(train_data) * SUBSET_RATIO)
    steps_per_epoch = subset_size // (BATCH_SIZE * GRAD_ACCUM_STEPS)
    total_steps = steps_per_epoch * EPOCHS

    print(f"Total training steps: {total_steps}")
    print(f"Warmup steps: {int(WARMUP_RATIO * total_steps)}")

    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=int(WARMUP_RATIO * total_steps),
        num_training_steps=total_steps,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

    # =========================================================
    # PREPROCESSING - FIXED VERSION
    # =========================================================
    def preprocess_text(example):
        try:
            src_text = example.get("source_text", "").strip()
            tgt_text = example.get("target_text", "").strip()
            src_lang = example.get("source_language")
            tgt_lang = example.get("target_language")

            if (
                not src_text
                or not tgt_text
                or src_lang not in SRC_LANG_MAP
                or tgt_lang not in TGT_LANG
            ):
                example["input_ids"] = [0]
                example["attention_mask"] = [0]
                example["labels"] = [0]
                example["_remove"] = True
                return example

            tokenizer.src_lang = SRC_LANG_MAP[src_lang]

            model_inputs = tokenizer(
                src_text,
                truncation=True,
                max_length=MAX_SOURCE_LEN,
            )

            labels = tokenizer(
                tgt_text,
                truncation=True,
                max_length=MAX_TARGET_LEN - 1,
            )

            if not model_inputs.get("input_ids") or not labels.get("input_ids"):
                example["input_ids"] = [0]
                example["attention_mask"] = [0]
                example["labels"] = [0]
                example["_remove"] = True
                return example

            tgt_lang_token = TGT_LANG[tgt_lang]
            tgt_lang_id = tokenizer.convert_tokens_to_ids(tgt_lang_token)
            labels_with_lang = [tgt_lang_id] + labels["input_ids"]

            example["input_ids"] = model_inputs["input_ids"]
            example["attention_mask"] = model_inputs.get(
                "attention_mask", [1] * len(model_inputs["input_ids"])
            )
            example["labels"] = labels_with_lang
            example["_remove"] = False

            return example

        except Exception as e:
            print(f"Warning: Error processing sample: {e}")
            example["input_ids"] = [0]
            example["attention_mask"] = [0]
            example["labels"] = [0]
            example["_remove"] = True
            return example

    # =========================================================
    # TRAINING LOOP (NO MID-VALIDATION)
    # =========================================================
    print("\n" + "=" * 60)
    print("🔥 STARTING TRAINING LOOP")
    print("=" * 60)

    model.train()
    global_step = 0
    training_start = time.time()

    for epoch in range(EPOCHS):
        epoch_start = time.time()
        print(f"\n{'='*60}")
        print(f"EPOCH {epoch+1}/{EPOCHS}")
        print(f"{'='*60}")

        subset_size = int(len(train_data) * SUBSET_RATIO)
        sampled = random.sample(train_data, subset_size)
        print(f"📊 Training on {len(sampled)} samples this epoch")

        train_ds = Dataset.from_list(sampled)

        if "input_ids" in train_ds.column_names and "labels" in train_ds.column_names:
            print("✅ Data is already tokenized, using directly")
            train_ds = train_ds.filter(
                lambda x: "input_ids" in x
                and "labels" in x
                and x["input_ids"] is not None
                and x["labels"] is not None
                and len(x["input_ids"]) > 0
                and len(x["labels"]) > 0
            )
            required_cols = ["input_ids", "labels"]
            keep_cols = [
                c
                for c in train_ds.column_names
                if c in required_cols or c == "attention_mask"
            ]
            train_ds = train_ds.remove_columns(
                [c for c in train_ds.column_names if c not in keep_cols]
            )
        else:
            print("🔄 Data needs tokenization, preprocessing...")

            original_size = len(train_ds)
            train_ds = train_ds.filter(
                lambda x: x.get("source_text") is not None
                and x.get("target_text") is not None
                and len(x["source_text"].strip()) > 0
                and len(x["target_text"].strip()) > 0
                and x.get("source_language") in SRC_LANG_MAP
                and x.get("target_language") in TGT_LANG
            )
            print(f"✅ After filtering: {len(train_ds)}/{original_size} samples")

            train_ds = train_ds.map(
                preprocess_text,
                desc="Tokenizing",
            )

            before_removal = len(train_ds)
            train_ds = train_ds.filter(lambda x: not x.get("_remove", False))
            removed = before_removal - len(train_ds)
            if removed > 0:
                print(f"⚠️  Removed {removed} samples due to tokenization errors")

            cols_to_keep = ["input_ids", "attention_mask", "labels"]
            cols_to_remove = [
                c for c in train_ds.column_names if c not in cols_to_keep
            ]
            if cols_to_remove:
                train_ds = train_ds.remove_columns(cols_to_remove)

        print(f"✅ Final dataset size: {len(train_ds)} samples")

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=data_collator,
        )

        optimizer.zero_grad()
        epoch_loss = 0.0

        for step, batch in enumerate(train_loader):
            batch = {
                k: v.to(DEVICE)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor)
            }

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(**batch)
                loss = outputs.loss / GRAD_ACCUM_STEPS

            loss.backward()
            epoch_loss += loss.item() * GRAD_ACCUM_STEPS

            if (step + 1) % GRAD_ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 10000 == 0:
                    avg_loss = epoch_loss / (step + 1)
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"Step {global_step:5d} | Loss: {avg_loss:.4f} | LR: {lr_now:.2e}"
                    )

                if global_step % SAVE_STEPS == 0:
                    ckpt_path = f"{OUTPUT_DIR}/checkpoint-{global_step}"
                    model.save_pretrained(ckpt_path)
                    tokenizer.save_pretrained(ckpt_path)
                    print(f"💾 Checkpoint saved → {ckpt_path}")

        epoch_time = (time.time() - epoch_start) / 60
        avg_epoch_loss = epoch_loss / len(train_loader)
        print(f"\n✅ Epoch {epoch+1} completed in {epoch_time:.1f} minutes")
        print(f"   Average loss: {avg_epoch_loss:.4f}")

    # =========================================================
    # FINAL SAVE
    # =========================================================
    print("\n" + "=" * 60)
    print("💾 SAVING FINAL MODEL")
    print("=" * 60)

    final_path = f"{OUTPUT_DIR}/final_model"
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"✅ Final model saved → {final_path}")

    training_time = (time.time() - training_start) / 3600
    print(f"\n{'='*60}")
    print("🎉 TRAINING COMPLETED!")
    print(f"{'='*60}")
    print(f"⏱️  Total time: {training_time:.2f} hours")
    print(f"📁 Output directory: {OUTPUT_DIR}")
    print(f"{'='*60}")

    model.eval()

    return final_path


def run_helsinki_finetune(
    dataset_file: str = "finetune_dataset.jsonl",
    model_name: str = "Helsinki-NLP/opus-mt-en-ar",
    model_path: str = "/dev/shm/opus_en_ar_model",
    output_dir: str = "/dev/shm/opus_en_ar_output",
    translations_dir: str = "/dev/shm/opus_en_ar_translations",
    max_source_len: int = 256,
    max_target_len: int = 256,
    batch_size: int = 4,
    grad_accum_steps: int = 8,
    lr: float = 3e-4,
    epochs: int = 3,
    subset_ratio: float = 0.2,
    warmup_ratio: float = 0.1,
    save_steps: int = 1000,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    src_lang_map: dict = None,
    tgt_lang_map: dict = None,
):
    """
    Function to run finetuning of the Helsinki-NLP/opus-mt-en-ar model
    using the same structure as the NLLB finetune function.
    Assumes dataset_file is a JSONL file with:
      - source_text
      - target_text
      - source_language (e.g., "en")
      - target_language (e.g., "ar")
    """
    import warnings
    warnings.filterwarnings("ignore")
    import os
    os.environ["PYTHONWARNINGS"] = "ignore"

    # HF Cache Setup
    HF_CACHE = "/dev/shm/hf_cache"
    os.environ["HF_HOME"] = HF_CACHE
    os.environ["TRANSFORMERS_CACHE"] = f"{HF_CACHE}/transformers"
    os.environ["HF_DATASETS_CACHE"] = f"{HF_CACHE}/datasets"
    os.environ["HF_EVALUATE_CACHE"] = f"{HF_CACHE}/evaluate"

    for path in [
        os.environ["TRANSFORMERS_CACHE"],
        os.environ["HF_DATASETS_CACHE"],
        os.environ["HF_EVALUATE_CACHE"],
        f"{HF_CACHE}/model_offload",
    ]:
        os.makedirs(path, exist_ok=True)

    # Imports
    import json
    import random
    import time
    import glob
    import shutil
    import torch
    from datasets import Dataset
    from torch.utils.data import DataLoader
    from transformers import (
        AutoTokenizer,
        AutoModelForSeq2SeqLM,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        get_scheduler,
    )
    from torch.optim import AdamW
    from huggingface_hub import snapshot_download
    from peft import (
        LoraConfig,
        get_peft_model,
        TaskType,
        prepare_model_for_kbit_training,
        PeftModel,
    )

    # GPU optimizations
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # For opus-mt-en-ar, source is English, target is Arabic; no NLLB language codes
    # but we keep the same interface and maps in case you add more variants later.
    if src_lang_map is None:
        # keep consistent keys with your dataset, values unused by tokenizer here
        src_lang_map = {"en": "en"}
    if tgt_lang_map is None:
        # target languages; again values are not special tokens for this model
        tgt_lang_map = {"ar": "ar"}

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(translations_dir, exist_ok=True)

    # =========================================================
    # LOAD MODEL
    # =========================================================
    print("\n" + "=" * 60)
    print("🚀 LOADING OPUS-MT EN→AR")
    print("=" * 60)

    if not os.path.exists(model_path) or len(os.listdir(model_path)) < 5:
        print("📥 Downloading model...")
        snapshot_download(
            repo_id=model_name,
            local_dir=model_path,
            local_dir_use_symlinks=False,
            resume_download=True,
        )

    print("\n📚 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    # MarianMT models generally define a pad token; if not, fall back to eos.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("\n⚙️  Loading model with 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    # =========================================================
    # CHECK FOR EXISTING CHECKPOINTS
    # =========================================================
    checkpoint_dirs = glob.glob(f"{output_dir}/checkpoint-*")
    resume_checkpoint = None

    if checkpoint_dirs:
        checkpoint_dirs.sort(key=lambda x: int(x.split("-")[-1]))
        resume_checkpoint = checkpoint_dirs[-1]
        print("\n" + "=" * 60)
        print(f"📂 FOUND EXISTING CHECKPOINT: {resume_checkpoint}")
        print("=" * 60)

    # =========================================================
    # LORA SETUP
    # =========================================================
    print("\n🎯 Setting up LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "wi",
            "wo",
        ],
        bias="none",
    )

    if resume_checkpoint:
        print("✅ Loading LoRA adapters from checkpoint...")
        model = PeftModel.from_pretrained(model, resume_checkpoint, is_trainable=True)
        for name, param in model.named_parameters():
            if "lora" in name.lower():
                param.requires_grad = True
    else:
        print("✅ Initializing new LoRA adapters...")
        model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()

    # =========================================================
    # LOAD DATA (SINGLE JSONL FILE)
    # =========================================================
    print("\n" + "=" * 60)
    print("📂 LOADING DATA")
    print("=" * 60)

    def load_jsonl(path):
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data.append(json.loads(line))
        return data

    train_data = load_jsonl(dataset_file)
    print(f"✅ Train: {len(train_data):,} samples")

    # =========================================================
    # GRADIENT FIXES
    # =========================================================
    print("\n🔧 Applying gradient fixes...")

    model.enable_input_require_grads()

    def make_inputs_require_grad(module, input, output):
        try:
            output.requires_grad_(True)
        except Exception:
            pass

    model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    if model.get_output_embeddings() is not None:
        model.get_output_embeddings().register_forward_hook(make_inputs_require_grad)

    if hasattr(model, "base_model"):
        model.base_model.get_input_embeddings().register_forward_hook(
            make_inputs_require_grad
        )

    model.train()
    print("✅ Gradient hooks applied")

    # =========================================================
    # OPTIMIZER & SCHEDULER SETUP
    # =========================================================
    print("\n🔧 Setting up optimizer and scheduler...")

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        eps=1e-8,
    )

    subset_size = max(1, int(len(train_data) * subset_ratio))
    steps_per_epoch = max(1, subset_size // (batch_size * grad_accum_steps))
    total_steps = steps_per_epoch * epochs

    print(f"📊 Training samples per epoch: {subset_size:,}")
    print(f"📊 Steps per epoch: {steps_per_epoch:,}")
    print(f"📊 Total training steps: {total_steps:,}")

    scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=int(warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
    )

    # =========================================================
    # CALCULATE STARTING POINT FROM CHECKPOINT
    # =========================================================
    global_step = 0
    start_epoch = 0

    if resume_checkpoint:
        global_step = int(resume_checkpoint.split("-")[-1])
        start_epoch = global_step // steps_per_epoch
        print(f"\n✅ Resuming from step: {global_step:,}")
        print(f"✅ Starting from epoch: {start_epoch + 1}")

        for _ in range(global_step):
            scheduler.step()
        print(f"✅ Scheduler synced to step {global_step:,}")

    # =========================================================
    # TRAINING LOOP
    # =========================================================
    print("\n" + "=" * 60)
    print("🔥 STARTING TRAINING LOOP")
    print("=" * 60)

    training_start = time.time()

    for epoch in range(start_epoch, epochs):
        print("\n" + "=" * 60)
        print(f"📅 EPOCH {epoch + 1}/{epochs}")
        print("=" * 60)

        # Sample a subset each epoch
        if subset_size > len(train_data):
            current_sample = train_data
        else:
            current_sample = random.sample(train_data, subset_size)

        sampled = []

        for item in current_sample:
            if (
                item.get("source_text")
                and item.get("target_text")
                and item.get("source_language") in src_lang_map
                and item.get("target_language") in tgt_lang_map
            ):
                # For opus-mt-en-ar, no tokenizer.src_lang; just encode source and target
                # Input: plain source sentence
                model_inputs = tokenizer(
                    item["source_text"],
                    truncation=True,
                    max_length=max_source_len,
                )

                # Labels: plain target sentence
                labels = tokenizer(
                    item["target_text"],
                    truncation=True,
                    max_length=max_target_len,
                )

                sampled.append(
                    {
                        "input_ids": model_inputs["input_ids"],
                        "attention_mask": model_inputs.get(
                            "attention_mask",
                            [1] * len(model_inputs["input_ids"]),
                        ),
                        "labels": labels["input_ids"],
                    }
                )

        train_ds = Dataset.from_list(sampled)
        print(f"✅ Dataset ready: {len(train_ds):,} samples")

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=data_collator,
            num_workers=2,
            pin_memory=True,
        )

        optimizer.zero_grad()
        epoch_loss = 0.0

        for step, batch in enumerate(train_loader):
            try:
                batch = {k: v.to(device) for k, v in batch.items()}

                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    outputs = model(**batch)
                    loss = outputs.loss / grad_accum_steps

                loss.backward()
                epoch_loss += loss.item() * grad_accum_steps

                if (step + 1) % grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                if step % 50 == 0:
                    torch.cuda.empty_cache()
                    import gc
                    gc.collect()

                if global_step % 100 == 0 and global_step > 0:
                    lr_now = scheduler.get_last_lr()[0]
                    avg_loss = epoch_loss / (step + 1)
                    print(
                        f"Step {global_step:7,d} | Loss: {avg_loss:.4f} | LR: {lr_now:.2e}"
                    )

                if (
                    global_step % save_steps == 0
                    and (step + 1) % grad_accum_steps == 0
                    and global_step > 0
                ):
                    ckpt_path = f"{output_dir}/checkpoint-{global_step}"
                    model.save_pretrained(ckpt_path)
                    tokenizer.save_pretrained(ckpt_path)
                    print(f"💾 Checkpoint saved → {ckpt_path}")

                    all_checkpoints = sorted(
                        glob.glob(f"{output_dir}/checkpoint-*"),
                        key=lambda x: int(x.split("-")[-1]),
                    )
                    if len(all_checkpoints) > 3:
                        for old_ckpt in all_checkpoints[:-3]:
                            shutil.rmtree(old_ckpt)
                            print(f"🗑️  Removed old checkpoint: {old_ckpt}")

                    torch.cuda.empty_cache()

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(
                        f"⚠️  OOM at step {global_step}, clearing cache and continuing..."
                    )
                    torch.cuda.empty_cache()
                    import gc
                    gc.collect()
                    continue
                else:
                    raise e

        print(
            f"✅ Epoch {epoch + 1} done | Avg loss: {epoch_loss / len(train_loader):.4f}"
        )

    # =========================================================
    # FINAL SAVE
    # =========================================================
    final_path = f"{output_dir}/final_model"
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)

    print("\n" + "=" * 60)
    print("🎉 TRAINING COMPLETE!")
    print(f"⏱️  Total time: {(time.time() - training_start) / 3600:.2f} hours")
    print(f"📁 Final model: {final_path}")
    print(f"📊 Final step: {global_step:,}")
    print("\n⚠️  FILES IN /dev/shm - COPY TO PERMANENT STORAGE!")
    print(f"   cp -r {output_dir} /your/permanent/location/")
    print("=" * 60)

    return final_path

