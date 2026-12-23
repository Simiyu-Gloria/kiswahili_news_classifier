# Annotation Guidelines - 2026 Kiswahili News Test Set

> Purpose: every annotator must label articles the same way, otherwise our
> agreement score (Cohen's / Fleiss' kappa) will be low and the test set will
> not be trustworthy. Read this fully before labelling; keep it open while you work.

## 1. Collection plan

| Outlet | Country | Role in the study | Target |
|---|---|---|---|
| BBC Swahili (bbc.com/swahili) | UK / East Africa | Same source as training data, newer -> measures **time drift only** (RQ1) | ~7 per topic |
| Taifa Leo (taifaleo.nation.co.ke) | Kenya | New source + newer -> **source shift** (RQ2) | ~7 per topic |
| Mwananchi (mwananchi.co.tz) | Tanzania | New source + newer -> **source shift** (RQ2) | ~7 per topic |

Total target: about **20 articles per topic x 7 topics = ~140 articles**.

Collection rules:
- Only articles **published in 2026**.
- Only full news articles of at least ~80 words: no photo galleries, videos,
  live blogs, opinion polls or one-paragraph briefs.
- Do not pick only the "obvious" examples - take articles as they come in each
  section, so the test set reflects real news.
- Paste the URL into `data/raw/urls_2026.csv` with the `outlet` and `country`
  columns filled in, then run `python 02a_collect_2026.py`.
- If an article fails to download, add it by hand to
  `data/raw/swa_2026_collection.csv` with an id starting with `M` (M001, M002...).

## 2. Labelling rules

- Give each article exactly **one** label: the **main topic of the article as a
  whole**, not a side mention.
- Judge from the **headline and text**, not from the website section it was in
  (the outlet is hidden in your sheet on purpose).
- Label **independently**: do not look at or discuss other annotators' sheets
  until everyone has finished.
- Use exactly these words (lowercase): `business`, `entertainment`, `health`,
  `politics`, `religion`, `sports`, `technology`.
- If none fits, write `none` - these articles are removed from the test set.
- Use the `notes` column for hard cases (one short sentence on why).

## 3. Topic definitions

| Label | Includes | Typical Kiswahili cues |
|---|---|---|
| **business** | economy, markets, companies, trade, taxes & prices as economic news, agriculture as a business, banking, jobs/unemployment figures | biashara, uchumi, soko, bei, benki, kampuni, ushuru, shilingi |
| **entertainment** | music, film, TV, celebrities, arts, fashion, culture events, beauty pageants | muziki, msanii, filamu, burudani, tamasha, wasanii |
| **health** | diseases, hospitals, medicine, public health, nutrition, medical research, health insurance (SHA/NHIF) | afya, hospitali, ugonjwa, dawa, chanjo, madaktari, wagonjwa |
| **politics** | government, elections, parliament, political parties, laws & policy debates, international relations, security policy | siasa, serikali, rais, bunge, uchaguzi, chama, waziri, mbunge |
| **religion** | faith communities, religious leaders, worship, religious festivals, church/mosque affairs | dini, kanisa, msikiti, askofu, imamu, ibada, Ramadhani, Krismasi |
| **sports** | all sports, athletes, clubs, competitions, transfers, sports federations | michezo, timu, mechi, bao, kocha, ligi, mwanariadha |
| **technology** | digital tech, internet, mobile phones & apps, AI, telecoms, science & innovation, cybersecurity, mobile money as a technology | teknolojia, mtandao, simu, intaneti, programu, akili mnemba (AI) |

## 4. Edge cases (decide by the MAIN focus)

| Situation | Label | Reason |
|---|---|---|
| A footballer's injury or recovery | sports | the story is about the sport/athlete |
| Government budget allocation to hospitals | health if about the health services; politics if about the parliamentary fight | main focus decides |
| A president attends a church service and speaks about elections | politics | the speech content is political |
| A bishop comments on a national religious festival | religion | |
| Safaricom profits / M-Pesa fees rise | business | money and company results |
| A new M-Pesa feature or app launch | technology | the product/technology is the focus |
| Ministry of Sports scandal or sports funding policy | sports if about the sport; politics if about the ministry/government fight | main focus decides |
| Musician enters politics | politics if about the campaign; entertainment if about their music/career | |
| COVID-style disease outbreak causing lockdown debate | health | the outbreak is the main event |
| Crime, accidents, weather, disasters with no clear topic above | none | not one of our 7 topics |

When truly torn between two labels, pick the one the **headline** emphasises and
write the other in `notes`.

## 5. Workflow

1. Collect URLs and run `python 02a_collect_2026.py` until ~140 articles are collected.
2. Create sheets: `python 02a_collect_2026.py --sheets sam gloria <member3>`.
3. Each person fills the `label` column in **their own** file in
   `data/annotation/` (Excel or Google Sheets is fine; save as CSV).
4. Run `python 02b_build_2026_set.py` (next step) to compute kappa, resolve
   disagreements by majority vote and build `data/processed/test_2026.csv`.
5. Articles where all annotators disagree are discussed as a group; the
   decision is recorded in the notes.
