from __future__ import annotations

from pathlib import Path

from labeling.batch_records import read_manifest, write_manifest


def submit(
    run_dir: Path | str, *, bedrock, s3, bucket: str, prefix: str, role_arn: str
) -> list[str]:
    run_dir = Path(run_dir)
    manifest = read_manifest(run_dir)
    pending = [part for part in manifest.parts if not part["job_arn"]]
    if not pending:
        raise ValueError(f"run {manifest.run_id} is already submitted: every part has a job")
    created = []
    base = f"{prefix.strip('/')}/{manifest.run_id}"
    for part in pending:
        stem = part["name"].removesuffix(".jsonl")
        key = f"{base}/input/{part['name']}"
        s3.upload_file(str(run_dir / "input" / part["name"]), bucket, key)
        part["input_uri"] = f"s3://{bucket}/{key}"
        part["output_uri"] = f"s3://{bucket}/{base}/output/{stem}/"
        response = bedrock.create_model_invocation_job(
            jobName=f"{manifest.run_id}-{stem}",
            clientRequestToken=f"{manifest.run_id}-{stem}",
            roleArn=role_arn,
            modelId=manifest.model_id,
            inputDataConfig={
                "s3InputDataConfig": {"s3InputFormat": "JSONL", "s3Uri": part["input_uri"]}
            },
            outputDataConfig={"s3OutputDataConfig": {"s3Uri": part["output_uri"]}},
        )
        part["job_arn"] = response["jobArn"]
        write_manifest(run_dir, manifest)
        created.append(part["job_arn"])
    return created


def status(run_dir: Path | str, *, bedrock) -> list[tuple[str, str]]:
    manifest = read_manifest(run_dir)
    rows = []
    for part in manifest.parts:
        if not part["job_arn"]:
            rows.append((part["name"], "NotSubmitted"))
            continue
        rows.append(
            (
                part["name"],
                bedrock.get_model_invocation_job(jobIdentifier=part["job_arn"])["status"],
            )
        )
    return rows
