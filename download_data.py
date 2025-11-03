# pip install datatrove, regex, pyarrow, orjson

from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.filters import LambdaFilter
from datatrove.pipeline.writers import JsonlWriter

from pathlib import Path

download_path = "/mnt/e/datasets/hf-fineweb"

def main():
    pipeline_exec = LocalPipelineExecutor(
        pipeline=[
            ParquetReader(
                "hf://datasets/HuggingFaceFW/fineweb/sample/10BT",
                # limit=1000,
            ),
            # LambdaFilter(lambda doc: "hugging" in doc.text),
            JsonlWriter(str(download_path)),
        ],
        tasks=10
    )

    pipeline_exec.run()

if __name__ == "__main__":
    main()