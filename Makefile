.PHONY: all build test bench coverage paper figures clean

all: build

build:
	cd crates/braidserve-core && cargo build --release

test:
	cd crates/braidserve-core && cargo test --all-targets

bench: build
	cd crates/braidserve-core && cargo run --release --bin braidserve-bench

coverage:
	cd crates/braidserve-core && \
		rm -f *.profraw default.profdata && \
		RUSTFLAGS="-C instrument-coverage" LLVM_PROFILE_FILE="braidserve-%p-%m.profraw" cargo test --all-targets && \
		llvm-profdata merge -sparse braidserve-*.profraw -o default.profdata && \
		echo "Merged default.profdata — run llvm-cov report against test binaries in target/debug/deps/"

figures:
	python3 paper/generate_svg_diagrams.py
	python3 paper/generate_figures.py
	cp paper/figures/*.png docs/assets/

paper:
	cd paper && tectonic -X compile main.tex && cp main.pdf braidserve_paper.pdf

clean:
	cd crates/braidserve-core && cargo clean && rm -f *.profraw default.profdata
