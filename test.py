import argparse
import os
from tqdm import tqdm
import json
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

url = "http://127.0.0.1:8000/v1/chat/completions"

headers = {"Content-Type": "application/json"}


def write_jsonl(output_file, data, append=True):
    mode = "a" if append else "w"
    with open(output_file, mode, encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def process_single_prompt(mes):
    if isinstance(mes, str):
        system_prompt = """You are an expert programmer. Your task is to provide a code solution within a single Markdown code block for the given programming problem. Do not include any direct execution commands, test cases, or usage examples within the code block."""
        mes = mes.split("<question>")[-1].split("</question>")[0].strip()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": mes},
        ]
        json_data = {"model": "qwen", "message": messages, "stream": False}

        try:
            response = requests.post(
                url=url, headers=headers, json=json_data, stream=False
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            return content, content, mes
        except Exception as e:
            return None, None, mes
    return None, None, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="autocodebench.jsonl")
    parser.add_argument("--output_file", type=str, default="output.json")
    parser.add_argument("--model_path", type=str, default="qwen3")
    parser.add_argument("--enable_thinking", action="store_true", help="reasoning mode")
    parser.add_argument("--greedy", action="store_true", help="greedy decoding")
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--max_tokens", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=20)
    args = parser.parse_args()

    # 打印所有参数
    for key, value in vars(args).items():
        print(f"{key}: {value}")
    print("=========")

    task_file = "/home/yelinzhong/filtered_subset.jsonl"

    dataset = []
    with open(task_file, encoding="utf8") as file:
        for line in file:
            d = json.loads(line)
            dataset.append(d)

    messages_key = "question"
    out_key = "output"
    out_with_think_key = out_key + "_with_think"

    print(len(dataset))

    # # 过滤已有数据
    if os.path.exists(args.output_file):
        with open(args.output_file, "r", encoding="utf-8") as file:
            existed_data = [json.loads(line) for line in file]
            existed_ids = set([item["question"].strip() for item in existed_data])
        dataset = [
            item for item in dataset if item["question"].strip() not in existed_ids
        ]

    if not dataset:
        exit(0)

    question_to_example = {
        example[messages_key].strip(): example for example in dataset
    }

    with ThreadPoolExecutor(max_workers=args.batch_size) as executor:
        futures = []
        prompts = [example[messages_key] for example in dataset]
        total = len(prompts)

        progress = tqdm(total=total, desc="处理进度")

        for i in range(min(args.batch_size, total)):
            future = executor.submit(process_single_prompt, prompts[i])
            futures.append((future, i))

        progressd = 0
        while progressd < total:
            for future, idx in futures:
                if future.done():
                    res, res_with_think, question = future.result()
                    if question in question_to_example:
                        example = question_to_example[question]
                        example[out_key] = res if res is not None else ""
                        write_jsonl(args.output_file, example, append=True)

                    futures.remove((future, idx))
                    progressd += 1
                    progress.update(1)

                    next_idx = idx + args.batch_size
                    if next_idx < total:
                        new_future = executor.submit(
                            process_single_prompt, prompts[next_idx]
                        )
                        futures.append((new_future, next_idx))

                    break

        progress.close()
