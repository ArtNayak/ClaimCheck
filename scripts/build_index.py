from app.retrieval import Retriever, build_index
from app.schemas import load_config, load_requirements


def main() -> None:
    cfg, reqs = load_config(), load_requirements()
    manifest = build_index(cfg.retrieval, reqs)
    print("policies:", list(manifest["policies"]))
    r = Retriever(cfg.retrieval, reqs)
    for req in reqs.requirements:
        top = r.search(req.policy_id, req.query)
        print(f"{req.id:4} top-1 {top[0].score:.3f}  {top[0].chunk_id}")


if __name__ == "__main__":
    main()
