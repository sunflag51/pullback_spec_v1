先人5人統合研究 v5.0（非公式の研究ソフト）
既存リポジトリの main.py を置換。requirements.txt はv4と同じ。
Streamlit画面で先人5人統合研究 v5.0 を選択。旧v4（CAN SLIM入力、固定VCP、カップ）とv3も選べます。
WMT、^GSPC、出来高代理SPY、同じ分析日・5年・10bp・逆行3%で比較してください。
全方式のGOは判定日の確定終値で候補化、翌始値で下限・上限・Stopを確認する仮定。実注文ではない。
W: 確定週30週線の傾き、4週連続上、週足雲。押し目は前3本の上向き20/50日線±1%、出来高収縮、反発出来高1.2倍。
Y: 前日まで35本谷線を当日安値で割り終値で回復（終値位置60%以上）、10本以内に安値維持・終値支持維持・低出来高（Spring日の80%以下）再確認。
O: 25〜50本の可変フラットベース、15%以内、事前上昇30%、出来高1.4倍、ピボット+5%以内。公式認定ではない。
M: 90本内左右2本確定高安から最後の2〜4収縮、幅80%以下へ、安値切り上げ、出来高減少、最終幅8%以内、最終出来高初回の80%以下。TT7＋RS代理＋市場。最終ピボット+2%以内。
U: v3 I＋週足・日足雲、市場、RS代理、需給警戒、市場出来高警戒。
P: 統合上抜け。Mの波突破優先、それ以外Oのフラット突破、TT7と共通条件、+2%上限。候補選択は終値で行う。
警戒：上昇条件終了の新規イベントと長期条件外を分離、短期価格悪化、上抜け失敗・出来高増にもかかわらず伸びない価格、旧CMF/OBVも参照。新方式はGO/WAIT、警戒は別表。
市場Distributionの代理は前日比-0.2%超下落かつ出来高増の直近25本単純カウント、5以上警戒。IBDの失効・stalling等の完全再現ではない。市場と個別株のカウントは分ける。
リバモア式: I/U/Pの同一初回候補（Stopまで5%以内）で、一括100%と試し玉50/30/20を比較。初回から+2/+4%、直前5本高値突破、全購入価格を手数料込みで超え、上昇・需給条件維持時のみ翌始値で追加。翌始値は判定終値以上1%以内、固定Stopまで5%以内。Stopは引き下げない。含み損追加禁止。20本固定、単一候補あたり配分資金の損益、複利口座シミュレーションではない。
原仕様A/Iは変更しない。正式RS Rating、CAN SLIMの時点別入力はv4に残す。新方式には所属セクター、決算前手仕舞い、正式な市場フォロースルー日、真の出来高プロファイル未実装。株価は調整後。取引所カレンダー照合なし、週足は金曜ラベルまで待つ。実市場検証・iPhone動作未確認。税、為替、実約定、追加滑りなし。
参考：Stan Weinstein, Secrets for Profiting in Bull and Bear Markets (1988); Mark Minervini, Trade Like a Stock Market Wizard / Think & Trade Like a Champion; William J. O'Neil, How to Make Money in Stocks; Jesse Livermore, How to Trade in Stocks (1940)。
Wyckoff: https://chartschool.stockcharts.com/table-of-contents/market-analysis/wyckoff-analysis-articles/the-wyckoff-method-a-tutorial
IBD: https://www.investors.com/how-to-invest/investors-corner/growth-stock-synopsys-blasted-from-this-bullish-pattern-found-in-many-market-winners/ （関連記事、URLが変わる場合あり）
IBD Distribution: https://shop.investors.com/Images/promotional/Wizards-QA.pdf
すべての数値近似は研究設定。先人が固定公式として提唱したものとは区別する。
テスト: python -m unittest discover -v
