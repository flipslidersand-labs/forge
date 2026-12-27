# 分析: forge

- 更新日: 2026-12-27
- 対象: `53dced8`
- 結論: CI で 649 件のテストが通り、設計の記録もある。一番の弱点は、関数の中に書いた定数を読まず、README の例でも違う計算に置き換わりうること。

このファイルは、改修の前に読む指針と問題点の一覧です。数字の推移は [metrics.csv](metrics.csv)、リポの概要と現状は [README](../README.md) にあります。GPU では何も動かしていません。カーネルの動きについて書いたことは、コードを読んで言えることだけです。

## 指針

- `src/` を直す PR では、どの op のどの書き方が変わるかを書く。GPU のテストは CI で走らないので、テンプレート(`src/forge/codegen/templates/`)を触ったら、GPU のある環境で `pytest -m gpu` を通した結果を PR に貼る。貼れないときは「GPU 未確認」と書く。
- 速さより先に、元の関数と同じ答えになることを守る。迷う入力は最適化せず、元の関数をそのまま動かす。判定は `src/forge/decorator.py` の `wrapper` と `src/forge/lowering/` に置く。
- op を足すときは、`src/forge/ops/registry.py`・`src/forge/lowering/`・テンプレート・`src/forge/codegen/triton_codegen.py` の 4 か所を同じ PR で変える(手順は `CONTRIBUTING.md`)。`src/forge/runtime/reference.py` は互換用の入口なので、実装を足さない。
- GPU の要らないテストは、`pytestmark = pytest.mark.gpu` の付いたファイルに置かない。R6 が直るまでは、テスト名・クラス名・ファイル名にも `gpu` を入れない。入れると CI で黙って外れる。
- `fix:`・`feat:`・`refactor:`・`perf:` のコミットが master に入ると、版が自動で上がる(`.releaserc.json`)。#21 が終わるまでは PyPI への公開が失敗し、GitHub の版だけが進む。文書や CI だけの変更は `docs:`・`ci:`・`chore:` にする。
- README の速度の表から、RMSNorm と SDPA causal の倍率を引用しない。前者は README 自身が 2 つの表の食い違いを注意していて、後者は、R1 のためにマスクなしの計算を測った可能性がある(未確認)。

## 観点別の評価

| 観点 | 評価 | 根拠 |
|---|---|---|
| 目的と構成 | 良い | 目的は「PyTorch の演算を速い GPU カーネルに置き換える」の 1 つ。`src/` の Python は 5,781 行で、判定・生成・探索・実行・保存がディレクトリで分かれている。op の情報は `src/forge/ops/registry.py` に集まっている |
| 正しさとテスト | 悪い | master の CI は 649 件成功・網羅率 87.10%(2026-12-26 の実行ログ)。ただし、定数の扱いで違う答えになりうる道が 2 つある(R1・R2)。GPU のテストは CI で 1 件も走らず、GPU の要らない 12 件も外れている(R6) |
| 運用と監視 | 注意 | カーネルの試し実行は別プロセスで行い、落ちても本体は残る(`src/forge/runtime/worker.py`)。一方、保存したキャッシュは次の起動で使えない(R3)。PyPI の版は古いまま(R4) |
| 進み方 | 注意 | PR は 33 本中 32 本がマージ済み、open の Issue は #21 の 1 件だけ。ただし `src/` と `tests/` は 2026-10-31 の最初の公開から変わっていない。その後は依存・CI・文書の更新だけ |
| 文書 | 注意 | README・ADR・`CONTRIBUTING.md` がそろい、README の「現状」も新しい。だが、効かない環境変数や、使っていない公開手順が残っている(R8) |

補足: `package.json` の `@semantic-release/changelog`・`@semantic-release/exec`・`@semantic-release/git` は `.releaserc.json` で使われていない。それでも依存更新の PR は来る(#29・#34)。外すと更新の手間が減る。

## 改善点

### R1 関数の中に書いた定数と引数の順番を読む

- 優先: 高
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `src/forge/lowering/__init__.py` の `identify` は、呼ばれた関数の名前と個数だけで op を決め、名前しか返さない。定数として渡るのは、`src/forge/decorator.py` の `wrapper` が見る引数だけ。README の SDPA の例は `is_causal=True` を関数の中に書いているので、`_sdpa_render_kwargs`(`src/forge/ops/registry.py`)は `False` とみなし、マスクなしのカーネルを作る。検証の相手も `False` で計算するので合格してしまう。`examples/bench_all.py` の `_sdpa_causal` も同じ書き方。`torch.softmax(x, dim=0)` や、引数を `(gate, x)` の順に書いた SwiGLU も同じ理由で違う計算になる。GPU での再現は未確認
- 直し方: `identify` が torch.fx のグラフから定数(`is_causal`・`dim`・`eps`・`scale`・`approximate`)と、引数がどの役かも取り出して返す。テンプレートが対応しない値や順番なら `None` を返し、元の関数を動かす。まず 1 つの呼び出しで済む op(SDPA・Softmax・LayerNorm・GELU・Linear)と SwiGLU から始める
- 完了条件: README の SDPA の例から作られるコードに `IS_CAUSAL=True` が入ることと、`dim=0` の Softmax と `(gate, x)` の順の SwiGLU が最適化されないことを、GPU なしのテストで確かめている
- Issue: なし

### R2 定数が違う呼び出しで、前のカーネルを使い回さない

- 優先: 高
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `src/forge/decorator.py` の `wrapper` は、作ったカーネルを形と型だけの鍵(`key`)で覚える。定数は鍵に入らない。SDPA のテンプレートは `IS_CAUSAL={{ is_causal }}` を作るときに埋め込み、呼び出し時の `is_causal` を使わない。このため、`is_causal` を引数に持つ関数を `False` で呼んだあと同じ形で `True` で呼ぶと、マスクなしの結果が返る。Softmax の `dim` も同じ。保存用の鍵(`src/forge/cache/key.py`)には定数が入っていて、こちらは正しい
- 直し方: `key` に `hash_constants(constants)`(`src/forge/ir/hashing.py`)を足す
- 完了条件: `_build` を差し替えたテストで、同じ形のまま `is_causal` を変えると 2 回作り、同じ値なら 1 回しか作らないことを確かめている
- Issue: なし

### R3 保存したキャッシュを、次の起動でも使えるようにする

- 優先: 高
- 観点: 運用と監視
- 状態: 未着手
- 根拠: `src/forge/runtime/loader.py` の `_HMAC_KEY` はプロセスごとに作り直す。`KernelRepository.get`(`src/forge/cache/repository.py`)は、別のプロセスが書いた行を検証できず、無かったことにする。`tests/test_cache.py` の `test_get_treats_hmac_mismatch_as_miss` もそれを正しい動きとしている。つまり `~/.forge/cache.db` は溜まるだけで、起動のたびに探索をやり直す。README の「2 回目以降は探索ゼロ」と `prewarm`(デプロイ前の事前生成)は、同じプロセスの中でしか成り立たない。保存した `kernel_code` を読んで使う場所も無く、`_build` は `params` からコードを作り直している
- 直し方: キャッシュから使うのは `params` だけにする。`SearchParams` に戻すときに全項目の型と範囲を確かめ、コードは今までどおり `generate` で作る。`kernel_code` の列は読まない。テンプレートの変更は、鍵の `template_hash` がすでに見分ける
- 完了条件: 別々の Python プロセスで `put` と `get` をして当たるテストがある。範囲外の `params` は無かったことにするテストもある
- Issue: なし

### R4 PyPI に v1.0.0 を出す

- 優先: 高
- 観点: 運用と監視
- 状態: 未着手
- 根拠: v1.0.0 は GitHub にだけあり、PyPI への公開は公開元の登録が無くて失敗した。`pip install kernelsmith` で入るのは 0.1.0(#21 の記述。PyPI の今の状態は未確認)。README の導入手順どおりに入れると、README の説明と違う版が入る
- 直し方: PyPI の登録は人が行う(手順は #21)。登録のあと、`release.yml` を手動で動かして v1.0.0 を公開する。R1〜R3 を直した版は、そのあとに出す
- 完了条件: 手動で動かした `publish-tag` の「Verify release is on PyPI」が成功し、次の自動リリースでも公開が通る
- Issue: #21

### R5 元の関数より遅いカーネルを採用しない

- 優先: 中
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: README と `src/forge/decorator.py` の説明は「速くならない場合は元の関数に戻す」と書く。実際の `_explore_candidates`(`src/forge/orchestrator.py`)は、最初に合格した候補をそのまま最良とし、比べるのは候補どうしだけ。`_build` も `best_params` があれば使う。README の表では SDPA が 0.94 倍、SDPA causal が 0.89 倍で、遅くなる op でも置き換わる
- 直し方: `_build` で、最良の候補と `baseline_benchmark` を `is_improvement` で比べ、速くなければ `None` を返す。キャッシュから読んだときも比べられるよう、`_check_cache` が捨てている `baseline_us` を結果に入れる。計測の道具が使う `Orchestrator` の結果は変えない
- 完了条件: worker の結果を差し替えたテストで、候補が元より遅いと `_forge_compiled` の値が `None` になる。キャッシュから読んだ場合も同じ
- Issue: なし

### R6 GPU の要らないテスト 12 件を CI で走らせる

- 優先: 中
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `.github/workflows/ci.yml` は `-k "not gpu"` で選ぶ。`-k` は名前の一部でも外すので、印の無い 8 件も外れる。`tests/test_run_gpu_script.py` の 1 件、`tests/test_search.py` の `TestSearchSpaceGpu` の 4 件、`tests/test_bayesian_generator.py`・`tests/test_device_consistency.py`・`tests/test_prewarm.py` の各 1 件。`tests/test_decorator.py` はファイル全体に gpu の印があり、GPU の要らない 4 件も外れる。2026-12-26 の CI は 681 件中 32 件を外している
- 直し方: `ci.yml` と `CONTRIBUTING.md`(3 か所)を `-m "not gpu"` にそろえる。README はすでに `-m`。`tests/test_decorator.py` の GPU の要らない 4 件は別のファイルへ移す
- 完了条件: CI のログで外れる件数が 20 件になり、`TestSearchSpaceGpu` と `GpuRunnerTest` が PASSED と出る
- Issue: なし

### R7 3 次元の入力でも最適化が効くようにする

- 優先: 中
- 観点: 目的と構成
- 状態: 未着手
- 根拠: `src/forge/ops/registry.py` の `_rmsnorm_primary` など 8 つは、`m, n = x.shape` のように 2 次元だけを受ける。SDPA だけが 3 次元。Transformer でふつうの `(batch, seq, hidden)` を渡すと例外になり、`_build_or_eager` が警告を出して元の関数に戻す。結果は正しいが、速くはならない。README の制約の表にも、2 次元だけとは書いていない
- 直し方: `decorator.py` で、最後の次元の計算と要素ごとの計算の op は、先頭の次元を 1 つにまとめて 2 次元で渡し、出力を元の形に戻す。難しい op は、README の表に「2 次元だけ」と書く
- 完了条件: 3 次元の RMSNorm と GELU で `_build` に 2 次元の仕様が渡り、出力の形が元と同じになるテストがある。残る op の制約が README の表にある
- Issue: なし

### R8 効かない設定と古い手順を文書から消す

- 優先: 低
- 観点: 文書
- 状態: 未着手
- 根拠: README の環境変数の表にある `FORGE_DISCORD_WEBHOOK` は、コードのどこでも読まれない。使うのは `DISCORD_WEBHOOK_COMPLETION` と `DISCORD_WEBHOOK_ERRORS`(`src/forge/notifiers/discord.py`)。`RELEASE.md` は `PYPI_TOKEN` を必須とし `poetry publish` で公開すると書くが、`release.yml` はどちらも使わない。同じ文書は `CHANGELOG.md` が自動で作られると書くが、中身は 1.20.5 で止まり、v1.0.0 の項が無い。`docs/data-model.md` の `experiments` の表は、コードに無い
- 直し方: README の表を実際の 2 つの変数に直す。`RELEASE.md` を今の `release.yml` に合わせて短くし、変更の記録は GitHub の Releases を見るよう書く。`docs/data-model.md` は、実装した表だけを残す
- 完了条件: `git grep -n 'FORGE_DISCORD_WEBHOOK\|PYPI_TOKEN\|poetry publish' -- README.md RELEASE.md` が 0 件で、`docs/data-model.md` の表が `repository.py` の `_init_schema` と一致する
- Issue: なし

### R9 起動に失敗し続けている PR Health を直すか消す

- 優先: 低
- 観点: 運用と監視
- 状態: 未着手
- 根拠: PR に大きさのラベルを付ける `.github/workflows/pr-health.yml` の `size-label` は、2026-12-12 以降の PR 側の実行 12 回がすべて `startup_failure`。2026-11-28 までは動いていた。毎日の `stale` は成功している。原因は未確認(GitHub の表示は「workflow ファイルの問題らしい」まで)
- 直し方: 失敗した実行の画面で原因を確かめる。呼び出している共通の workflow の変更が原因なら、それに合わせて直す。ラベルを使っていないなら `size-label` を消す
- 完了条件: 次の PR で PR Health が成功するか、PR では動かなくなり、`startup_failure` が出ない
- Issue: なし
