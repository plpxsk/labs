"""Download the open MMRF CoMMpass case records from the NCI Genomic Data Commons.

No account needed. Writes one JSON file of about 150 MB.
"""
import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

from labs import config


def download(path):
    query = urllib.parse.urlencode({
        "filters": json.dumps({
            "op": "=",
            "content": {"field": "project.project_id", "value": config.GDC_PROJECT},
        }),
        "expand": config.GDC_EXPAND,
        "size": config.GDC_CASE_LIMIT,
        "format": "json",
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"{config.GDC_CASES}?{query}", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=config.RAW)
    args = parser.parse_args()
    download(args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
