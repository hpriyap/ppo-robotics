IMAGE=ppo-robotics

# ── local (CPU) ───────────────────────────────────────────────────────────────
build:
	docker build -t $(IMAGE) .

run-local:
	docker run --rm \
		-v $(PWD)/results:/app/results \
		$(IMAGE)

evaluate-local:
	docker run --rm \
		-v $(PWD)/results:/app/results \
		$(IMAGE) python evaluate.py --episodes 5

# ── EC2 (GPU) ─────────────────────────────────────────────────────────────────
run-gpu:
	docker run --gpus all --rm \
		-v $(PWD)/results:/app/results \
		-d --name ppo_training \
		$(IMAGE)

logs:
	docker logs -f ppo_training

# ── AWS helpers ───────────────────────────────────────────────────────────────
spin-up:
	bash aws/spin_up.sh

download:
	bash aws/download_results.sh $(IP)

stop:
	bash aws/stop_instance.sh

push:
	docker tag $(IMAGE) yourdockerhub/$(IMAGE):latest
	docker push yourdockerhu/$(IMAGE):latest

.PHONY: build run-local evaluate-local run-gpu logs spin-up download stop push
