---
license: cc-by-4.0
language: [en]
task_categories: [tabular-regression]
tags: [real-estate, sri-lanka, house-prices, colombo, gampaha, kalutara]
pretty_name: Sri Lanka Western Province House Prices (ikman.lk 2022-2026)
size_categories: [10K<n<100K]
---

# Sri Lanka Western Province House Prices (ikman.lk, 2022-2023, 2025 and 2026)

## Summary
Cleaned listings of **houses for sale** in Sri Lanka's Western Province (Colombo, Gampaha and
Kalutara districts), collected from the public classifieds site **ikman.lk**, together with
the **Central Bank of Sri Lanka Land Valuation Indicator (LVI)** used to adjust prices for
market inflation. Prepared for the CM3720 Machine Learning assessment (University of Moratuwa).

| Split | Rows | Posting period | Use |
|---|---|---|---|
| `train.csv` | 15,158 | Sep 2022 - Apr 2023 | model training |
| `eval.csv` | 3,818 | Sep 2022 - Apr 2023 | random 20% hold-out (model selection, quality gate) |
| `future.csv` | 7,615 | Nov 2025 - Jan 2026 | out-of-time test + production replay |
| `recent.csv` | 1,167 | Oct - Dec 2026 | second out-of-time test + production replay |

Raw inputs: 44,074 (2022-23), 13,437 (2025-26) and 1,416 (Oct-Dec 2026, scraped 5 Dec 2026)
ads before cleaning; 18 ads of the 2026 scrape already present in the 2025 scrape were removed.
Districts: Colombo 72%, Gampaha 21%, Kalutara 7% in 2022-26; the 2026 scrape is balanced
(Colombo 395, Gampaha 384, Kalutara 388).

## Sources
* ikman.lk "Houses for sale" ads, Western Province (public listings; seller names and phone
  numbers removed).
* Central Bank of Sri Lanka - Land Valuation Indicator, residential, by district (half-yearly,
  base 2017 H2 = 100). Values flagged `EST` are estimates; Colombo values are published (`ACT`).
* Coordinates: sub-location geocoding (median per town), see `data/geo/sri_lanka_gazetteer.csv`.

## Columns
| Column | Type | Description |
|---|---|---|
| district | category | colombo / gampaha / kalutara |
| sub_location | category | town / suburb as given in the ad (lower-case, 71 in training) |
| house_sqft | float | floor area in square feet (300 - 15,000) |
| land_perches | float | land extent in perches (1 perch = 272.25 sqft; 1.5 - 200) |
| bedrooms, bathrooms | int | 1 - 10 |
| lat, lon | float | sub-location coordinates (WGS84) |
| is_brand_new, is_luxury, is_furnished | 0/1 | keywords in the ad description (boilerplate removed) |
| storeys | int | 1/2/3 if stated in the description, 0 = not stated |
| price_lkr | float | asking price in LKR (target before transformation) |
| posted_date | datetime | ad posting time (UTC) |
| lvi | float | district residential LVI for the posting half-year |
| real_price | float | `price_lkr * 100 / lvi` (price in index-base rupees) |
| log_real_price | float | `log(real_price)` - the model's training target |

## Cleaning
District filter; numeric coercion; sanity bounds on price (Rs. 2 Mn - 1.5 Bn), floor area, land,
rooms and price per sqft (Rs. 2,000 - 150,000) to remove data-entry errors (e.g. price typed in
millions, land in sqft); removal of re-posted ads (same description hash + size + rooms, and
same location + price + size); keyword features extracted only from the seller's text (page
boilerplate and "similar ads" removed). Code: `src/data.py` in the GitHub repository.

## Known limitations
* **Asking prices, not transaction prices**; negotiation discounts are not observed.
* Colombo is over-represented; Kalutara has few rows, so its estimates are less reliable.
* Keyword flags are noisy (e.g. "luxury" is marketing language); storeys is unknown for 73%.
* Coordinates are town-level, not property-level; location within a town is not captured.
* The LVI measures land value; using it to deflate house prices assumes buildings follow
  land-value trends. Recent LVI values are CBSL estimates.
* There is a 2.5-year gap (Apr 2023 - Nov 2025) with no listings.
* The 2026 scrape has no year in its posting dates ("05 Dec 3:40 pm"); the year is inferred
  from the scrape date. The CBSL LVI is only published to 2025 H2, so 2026 listings use the
  2025 H2 index (2026 market growth is not deflated).

## Citation
ikman.lk (Saltside Technologies) public listings; Central Bank of Sri Lanka, Land Valuation
Indicator. Please cite the GitHub repository when using this dataset.
