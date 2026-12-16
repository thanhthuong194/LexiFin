# Eval set check

- questions: 117
- errors: 0
- warnings: 99
- skipped: 3, ranking 1, relation 1, temporal_change 1

## Errors

None.

## Warnings

`answer_number_unknown` 26, `graph_predicate_missing` 26, `graph_scope_missing` 11, `near_duplicate` 6, `period_mismatch` 26, `relative_time` 1, `skipped` 3

| task | check | detail |
|---|---|---|
| g0001 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0002 | answer_number_unknown | 500 |
| g0003 | answer_number_unknown | 500 |
| g0003 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0004 | answer_number_unknown | 500 |
| g0004 | graph_scope_missing | S&P 500 companies in SIC major group 37 |
| g0004 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0005 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0006 | near_duplicate | close to g0021 (Jaccard 0.82) |
| g0007 | answer_number_unknown | 500 |
| g0008 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0009 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0010 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0011 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0012 | answer_number_unknown | 500 |
| g0014 | graph_scope_missing | S&P 500 companies in SIC major group 50 |
| g0015 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0016 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0019 | answer_number_unknown | 500 |
| g0019 | near_duplicate | close to g0029 (Jaccard 0.84) |
| g0019 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0020 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0024 | answer_number_unknown | 500 |
| g0024 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0025 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0027 | answer_number_unknown | 500 |
| g0027 | graph_scope_missing | S&P 500 companies in SIC 6798 (Real Estate Investment Trusts) |
| g0028 | answer_number_unknown | 500 |
| g0030 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0032 | answer_number_unknown | 2.03 |
| g0034 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0035 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0037 | answer_number_unknown | 2.05 |
| g0039 | answer_number_unknown | 500 |
| g0040 | skipped | the only layer-1 row for NRG's Vivint Segment is goodwill 0 at FY2022 (before the March 2023 acquisition), so 'first reported in FY2022' is an artifact. |
| g0042 | answer_number_unknown | 3.01 |
| g0043 | answer_number_unknown | 500 |
| g0044 | graph_scope_missing | S&P 500 companies in SIC major group 37 |
| g0045 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0047 | answer_number_unknown | 500; 2.06 |
| g0050 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0052 | answer_number_unknown | 500; 2.01 |
| g0052 | graph_scope_missing | S&P 500 companies in SIC major group 35 |
| g0055 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0057 | answer_number_unknown | 5.03 |
| g0058 | graph_predicate_missing | en |
| g0059 | graph_scope_missing | S&P 500 companies in SIC major group 50 |
| g0060 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0060 | relative_time | en: relative period, untagged |
| g0062 | answer_number_unknown | 5.02 |
| g0067 | answer_number_unknown | 500 |
| g0067 | near_duplicate | close to g0077 (Jaccard 0.89) |
| g0069 | graph_predicate_missing | en |
| g0069 | graph_predicate_missing | vi |
| g0071 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0073 | graph_predicate_missing | en |
| g0074 | graph_predicate_missing | en |
| g0074 | graph_predicate_missing | vi |
| g0075 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0079 | answer_number_unknown | 500 |
| g0079 | graph_predicate_missing | en |
| g0079 | graph_predicate_missing | vi |
| g0079 | near_duplicate | close to g0112 (Jaccard 0.90) |
| g0084 | graph_predicate_missing | en |
| g0084 | graph_predicate_missing | vi |
| g0084 | near_duplicate | close to g0115 (Jaccard 0.83) |
| g0087 | answer_number_unknown | 500 |
| g0089 | graph_predicate_missing | en |
| g0089 | graph_predicate_missing | vi |
| g0092 | graph_scope_missing | S&P 500 companies in SIC major group 38 |
| g0094 | graph_predicate_missing | en |
| g0094 | graph_predicate_missing | vi |
| g0094 | graph_scope_missing | S&P 500 companies in SIC major group 62 |
| g0098 | skipped | Regions Financial's FY2020 'revenue' in layer 1 is RevenueFromContractWithCustomerIncludingAssessedTax (84M USD, a fee-income subset; a bank's total revenue is ~6B), so the ranking is wrong. |
| g0099 | answer_number_unknown | 500 |
| g0099 | graph_predicate_missing | en |
| g0099 | graph_predicate_missing | vi |
| g0100 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0102 | graph_scope_missing | S&P 500 companies in SIC major group 20 |
| g0103 | answer_number_unknown | 500 |
| g0103 | graph_predicate_missing | en |
| g0103 | graph_predicate_missing | vi |
| g0105 | answer_number_unknown | 500 |
| g0105 | graph_scope_missing | S&P 500 companies in SIC 6798 (Real Estate Investment Trusts) |
| g0106 | graph_predicate_missing | en |
| g0106 | graph_predicate_missing | vi |
| g0107 | skipped | one answer member is the raw XBRL name 'AllSalesTypeProductsAndServices' and 'Vehicles Parts And Accessories' / 'Sale Of Used Vehicles' are camel-split labels; the list cannot be phrased as a natural product-line answer. |
| g0108 | graph_scope_missing | S&P 500 companies in SIC major group 28 |
| g0109 | graph_predicate_missing | en |
| g0109 | graph_predicate_missing | vi |
| g0111 | answer_number_unknown | 500 |
| g0111 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0112 | answer_number_unknown | 500 |
| g0112 | graph_predicate_missing | en |
| g0112 | graph_predicate_missing | vi |
| g0115 | graph_predicate_missing | en |
| g0115 | graph_predicate_missing | vi |
| g0116 | period_mismatch | en ((), ()) vs vi ((), ('FY',)) |
| g0119 | near_duplicate | close to g0120 (Jaccard 0.82) |

## Evidence from other filings

None.

## Splits

| question type | dev | test |
|---|---|---|
| aggregation | 5 | 20 |
| multi_hop | 14 | 11 |
| ranking | 5 | 14 |
| relation | 16 | 13 |
| temporal_change | 7 | 12 |

| tag | dev | test |
|---|---|---|
| calendar_period | 4 | 7 |
| cohort | 22 | 40 |
| first_seen | 2 | 5 |
| fiscal_calendar | 16 | 30 |
| graph | 47 | 70 |
| layer1 | 47 | 70 |
| relative_time | 13 | 8 |
| series | 3 | 5 |
| set_answer | 26 | 38 |
| small_company | 20 | 36 |
| two_hop | 14 | 11 |

## Coverage (accepted questions)

### question_type

| value | questions |
|---|---|
| aggregation | 25 |
| multi_hop | 25 |
| ranking | 19 |
| relation | 29 |
| temporal_change | 19 |

### data_kind

| value | questions |
|---|---|
| graph | 117 |

### persona

| value | questions |
|---|---|
| Vietnamese retail investor | 20 |
| compliance officer | 19 |
| equity analyst | 19 |
| finance student | 19 |
| financial journalist | 20 |
| retail investor | 20 |

### mention_style

| value | questions |
|---|---|
| name | 83 |
| ticker | 34 |

### company

| value | questions |
|---|---|
| (none) | 50 |
| 3M CO | 2 |
| ALEXANDRIA REAL ESTATE EQUITIES, INC. | 1 |
| APA Corp | 1 |
| AT&T INC. | 1 |
| AXON ENTERPRISE, INC. | 1 |
| Airbnb, Inc. | 1 |
| Aon plc | 1 |
| Archer-Daniels-Midland Co | 1 |
| BALL Corp | 1 |
| BERKSHIRE HATHAWAY INC | 1 |
| BIO-TECHNE Corp | 1 |
| BROWN FORMAN CORP | 1 |
| BXP, Inc. | 2 |
| Broadcom Inc. | 1 |
| CHARTER COMMUNICATIONS, INC. /MO/ | 1 |
| COMFORT SYSTEMS USA INC | 1 |
| CRH PUBLIC LTD CO | 1 |
| Carnival Corp Ltd. | 2 |
| Corteva, Inc. | 1 |
| DARDEN RESTAURANTS INC | 1 |
| DELTA AIR LINES, INC. | 1 |
| DEVON ENERGY CORP/DE | 2 |
| DOVER Corp | 1 |
| EBAY INC | 1 |
| ECOLAB INC. | 1 |
| EQUIFAX INC | 1 |
| EXELON CORP | 2 |
| Eaton Corp plc | 1 |
| FASTENAL CO | 2 |
| GENERAL ELECTRIC CO | 1 |
| HALLIBURTON CO | 1 |
| INTERNATIONAL BUSINESS MACHINES CORP | 1 |
| Intercontinental Exchange, Inc. | 1 |
| KKR & Co. Inc. | 1 |
| LAS VEGAS SANDS CORP | 1 |
| LOEWS CORP | 1 |
| MARSH & MCLENNAN COMPANIES, INC. | 1 |
| MASCO CORP /DE/ | 1 |
| MCKESSON CORP | 2 |
| MICROCHIP TECHNOLOGY INC | 1 |
| MID AMERICA APARTMENT COMMUNITIES INC. | 1 |
| Marathon Petroleum Corp | 1 |
| Medtronic plc | 1 |
| Merck & Co., Inc. | 1 |
| Motorola Solutions, Inc. | 1 |
| NEWMONT Corp /DE/ | 1 |
| NEWS CORP | 1 |
| NEXTERA ENERGY INC | 2 |
| NORTHERN TRUST CORP | 1 |
| NetApp, Inc. | 1 |
| O REILLY AUTOMOTIVE INC | 1 |
| OCCIDENTAL PETROLEUM CORP /DE/ | 1 |
| OMNICOM GROUP INC. | 1 |
| ON SEMICONDUCTOR CORP | 1 |
| ORACLE CORP | 1 |
| PNC FINANCIAL SERVICES GROUP, INC. | 1 |
| PPL Corp | 1 |
| Philip Morris International Inc. | 1 |
| Prologis, Inc. | 1 |
| REGENERON PHARMACEUTICALS, INC. | 1 |
| RESMED INC | 2 |
| REVVITY, INC. | 1 |
| S&P Global Inc. | 1 |
| SBA COMMUNICATIONS CORP | 1 |
| SLB LIMITED/NV | 1 |
| TAKE TWO INTERACTIVE SOFTWARE INC | 1 |
| TEXAS INSTRUMENTS INC | 1 |
| TRIMBLE INC. | 1 |
| Texas Pacific Land Corp | 2 |
| UNITEDHEALTH GROUP INC | 1 |
| VERIZON COMMUNICATIONS INC | 1 |
| Ventas, Inc. | 1 |
| WEST PHARMACEUTICAL SERVICES INC | 1 |
| Walmart Inc. | 1 |

### form

| value | questions |
|---|---|

### section_topic

| value | questions |
|---|---|

### chunk_kind

| value | questions |
|---|---|

### fiscal_year

| value | questions |
|---|---|

### cell.template

| value | questions |
|---|---|
| auditor_and_country | 8 |
| auditor_change | 4 |
| auditor_of | 5 |
| cohort_top | 12 |
| companies_by_auditor | 6 |
| companies_filed_item | 7 |
| companies_in_country | 8 |
| companies_on_exchange | 4 |
| exchanges_of | 3 |
| filed_items | 4 |
| filter_then_rank | 5 |
| geographies_of | 4 |
| member_first_seen | 4 |
| member_last_seen | 3 |
| member_value | 5 |
| metric_trend | 8 |
| named_ranking | 7 |
| products_of | 3 |
| segments_of | 5 |
| shared_auditor_peers | 12 |

### cell.shape

| value | questions |
|---|---|
| ranking | 19 |
| series | 8 |
| set | 64 |
| value | 26 |

### cell.cik

| value | questions |
|---|---|
| 0000007084 | 1 |
| 0000009389 | 1 |
| 0000014693 | 1 |
| 0000027904|0000062996|0001551182 | 1 |
| 0000029905 | 1 |
| 0000029989 | 1 |
| 0000031462 | 1 |
| 0000031791 | 1 |
| 0000033185|0000040545|0000815556 | 1 |
| 0000045012|0000087347|0001090012|0001510295 | 1 |
| 0000051143 | 1 |
| 0000060086 | 1 |
| 0000062709|0000073124|0001067983 | 1 |
| 0000064040 | 1 |
| 0000066740 | 2 |
| 0000068505|0000097476|0001002047|0001730168 | 1 |
| 0000104169 | 1 |
| 0000105770 | 1 |
| 0000310158 | 1 |
| 0000315293 | 1 |
| 0000713676 | 1 |
| 0000731766 | 1 |
| 0000732712 | 1 |
| 0000732717 | 1 |
| 0000740260 | 1 |
| 0000753308 | 2 |
| 0000797468 | 1 |
| 0000815097 | 2 |
| 0000815556 | 1 |
| 0000827054 | 1 |
| 0000842023|0000927653|0000943819|0001613103 | 1 |
| 0000849395 | 1 |
| 0000864749 | 1 |
| 0000872589 | 1 |
| 0000898173 | 1 |
| 0000912595 | 1 |
| 0000922224 | 1 |
| 0000927653 | 1 |
| 0000940944 | 1 |
| 0000943819 | 1 |
| 0000946581 | 1 |
| 0001034054 | 1 |
| 0001035443 | 1 |
| 0001035983 | 1 |
| 0001037540 | 2 |
| 0001045609 | 1 |
| 0001065088|0001300514|0001559720 | 1 |
| 0001069183 | 1 |
| 0001090012 | 1 |
| 0001091667 | 1 |
| 0001097864 | 1 |
| 0001109357 | 2 |
| 0001164727 | 1 |
| 0001341439 | 1 |
| 0001404912 | 1 |
| 0001413329 | 1 |
| 0001564708 | 1 |
| 0001571949 | 1 |
| 0001755672 | 1 |
| 0001811074 | 2 |
| 0001841666 | 1 |

### cell.sector

| value | questions |
|---|---|
| Communication | 8 |
| Consumer Discretionary | 5 |
| Consumer Staples | 6 |
| Energy | 8 |
| Financials | 7 |
| Health Care | 8 |
| Industrials | 8 |
| Information Technology | 6 |
| Materials | 7 |
| Real Estate | 9 |
| Utilities | 7 |

### cell.size_decile

| value | questions |
|---|---|
| 1 | 5 |
| 10 | 6 |
| 2 | 8 |
| 3 | 6 |
| 3|6|1 | 1 |
| 4 | 6 |
| 4|1|6|1 | 1 |
| 5 | 5 |
| 5|9|2 | 1 |
| 6 | 7 |
| 6|10|4 | 1 |
| 7 | 6 |
| 7|4|5|2 | 1 |
| 8 | 5 |
| 8|1|4 | 1 |
| 9 | 6 |
| 9|3|6|2 | 1 |

### cell.fiscal_year

| value | questions |
|---|---|
| 2019 | 12 |
| 2020 | 8 |
| 2021 | 13 |
| 2022 | 11 |
| 2023 | 13 |
| 2024 | 12 |
| 2025 | 15 |
| 2026 | 8 |

### cell.fiscal_period

| value | questions |
|---|---|
| 2021-Q4 | 2 |
| 2022-Q1 | 1 |
| 2022-Q2 | 2 |
| 2023-Q2 | 1 |
| 2023-Q3 | 1 |
| 2024-Q1 | 1 |
| 2024-Q2 | 1 |
| 2026-Q1 | 1 |
| 2026-Q2 | 1 |
| FY | 88 |
| Q1 | 1 |
| Q2 | 1 |
| Q3 | 2 |

### cell.edge

| value | questions |
|---|---|
| 8-K | 11 |
| AUDITED_BY | 27 |
| AUDITED_BY|OPERATES_IN | 8 |
| HAS_SEGMENT | 5 |
| LISTED_ON | 7 |
| OPERATES_IN | 17 |
| SELLS | 3 |

### cell.answer_size

| value | questions |
|---|---|
| 1 | 26 |
| 10 | 1 |
| 11 | 1 |
| 12 | 1 |
| 13 | 2 |
| 15 | 1 |
| 2 | 21 |
| 3 | 29 |
| 4 | 14 |
| 5 | 11 |
| 6 | 2 |
| 7 | 2 |
| 8 | 4 |
| 9 | 2 |

### tag

| value | questions |
|---|---|
| calendar_period | 11 |
| cohort | 62 |
| first_seen | 7 |
| fiscal_calendar | 46 |
| graph | 117 |
| layer1 | 117 |
| relative_time | 21 |
| series | 8 |
| set_answer | 64 |
| small_company | 56 |
| two_hop | 25 |

### cell.cohort

| value | questions |
|---|---|
| sector:Communication | 2 |
| sector:Consumer Staples | 2 |
| sector:Energy | 2 |
| sector:Materials | 2 |
| sector:Real Estate | 2 |
| sector:Utilities | 2 |
| sic2:13 | 2 |
| sic2:20 | 2 |
| sic2:28 | 2 |
| sic2:34 | 1 |
| sic2:35 | 2 |
| sic2:36 | 2 |
| sic2:37 | 2 |
| sic2:38 | 2 |
| sic2:48 | 2 |
| sic2:49 | 2 |
| sic2:50 | 2 |
| sic2:62 | 1 |
| sic2:63 | 1 |
| sic2:67 | 2 |
| sic2:80 | 2 |
| sic:1311 | 1 |
| sic:2834 | 2 |
| sic:3572 | 2 |
| sic:3674 | 2 |
| sic:3823 | 2 |
| sic:3826 | 2 |
| sic:3841 | 2 |
| sic:4911 | 1 |
| sic:4931 | 1 |
| sic:6411 | 2 |
| sic:6798 | 2 |
| sic:7372 | 2 |
| sic:7389 | 2 |

### cell.metric

| value | questions |
|---|---|
| buybacks | 3 |
| capex | 2 |
| dividends_paid | 2 |
| eps_diluted | 2 |
| goodwill | 2 |
| gross_profit | 1 |
| long_term_debt | 2 |
| net_income | 2 |
| operating_cash_flow | 2 |
| operating_income | 1 |
| rd_expense | 2 |
| revenue | 2 |
| total_assets | 4 |

### cell.item_code

| value | questions |
|---|---|
| 2.01 | 1 |
| 2.03 | 1 |
| 2.05 | 1 |
| 2.06 | 1 |
| 3.01 | 1 |
| 5.02 | 1 |
| 5.03 | 1 |
