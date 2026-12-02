import pytest

from labeling.batch_jobs import status, submit
from labeling.batch_records import Variant, prepare, read_manifest
from labeling.keys import KeyedItem
from labeling.tests.batch_fakes import FakeBedrock, FakeS3
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")


def _run(tmp_path, n=400, max_records=100):
    items = [KeyedItem(f"k{i}", f"articulo {i}", 1) for i in range(n)]
    prepare(
        tmp_path / "run",
        items,
        TAXONOMY,
        run_id="r1",
        model_id="anthropic.m",
        region="us-east-1",
        variants=[Variant("names", 2)],
        body_format="converse",
        excerpts_path=None,
        guidelines_version=None,
        min_records=100,
        max_records=max_records,
    )
    return tmp_path / "run"


def test_submit_uploads_each_part_and_records_its_job(tmp_path):
    run = _run(tmp_path)
    bedrock, s3 = FakeBedrock(), FakeS3()
    arns = submit(run, bedrock=bedrock, s3=s3, bucket="b", prefix="labelling", role_arn="arn:role")
    assert len(arns) == 2
    assert ("b", "labelling/r1/input/part-000.jsonl") in s3.objects
    job = bedrock.created[0]
    assert (
        job["jobName"] == "r1-part-000"
        and job["modelId"] == "anthropic.m"
        and job["roleArn"] == "arn:role"
    )
    assert (
        job["inputDataConfig"]["s3InputDataConfig"]["s3Uri"]
        == "s3://b/labelling/r1/input/part-000.jsonl"
    )
    assert (
        job["outputDataConfig"]["s3OutputDataConfig"]["s3Uri"]
        == "s3://b/labelling/r1/output/part-000/"
    )
    assert job["clientRequestToken"] == "r1-part-000"
    assert all(p["job_arn"] for p in read_manifest(run).parts)


def test_submit_refuses_a_run_already_submitted(tmp_path):
    run = _run(tmp_path)
    submit(run, bedrock=FakeBedrock(), s3=FakeS3(), bucket="b", prefix="p", role_arn="r")
    with pytest.raises(ValueError, match="run r1 is already submitted: every part has a job"):
        submit(run, bedrock=FakeBedrock(), s3=FakeS3(), bucket="b", prefix="p", role_arn="r")


def test_submit_resumes_only_the_parts_without_a_job(tmp_path):
    run = _run(tmp_path)

    class FailsSecond(FakeBedrock):
        def create_model_invocation_job(self, **kwargs):
            if len(self.created) == 1:
                raise RuntimeError("throttled")
            return super().create_model_invocation_job(**kwargs)

    with pytest.raises(RuntimeError):
        submit(run, bedrock=FailsSecond(), s3=FakeS3(), bucket="b", prefix="p", role_arn="r")
    assert [bool(p["job_arn"]) for p in read_manifest(run).parts] == [True, False]
    second = FakeBedrock()
    submit(run, bedrock=second, s3=FakeS3(), bucket="b", prefix="p", role_arn="r")
    assert [c["jobName"] for c in second.created] == ["r1-part-001"]


def test_status_reads_each_job_without_changing_the_manifest(tmp_path):
    run = _run(tmp_path)
    submit(run, bedrock=FakeBedrock(), s3=FakeS3(), bucket="b", prefix="p", role_arn="r")
    before = (run / "manifest.json").read_text(encoding="utf-8")
    arn = read_manifest(run).parts[0]["job_arn"]
    assert status(run, bedrock=FakeBedrock({arn: "Completed"}))[0] == (
        "part-000.jsonl",
        "Completed",
    )
    assert (run / "manifest.json").read_text(encoding="utf-8") == before
