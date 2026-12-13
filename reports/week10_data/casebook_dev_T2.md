# Week 10 casebook (runs/w10/cs_dev/oss; synthetic cases only)


## L1 detector over-mask (task number hidden): `RA_SLM3` fails, `RA_GOLD` is the control

**cs-dev-S1-000** (S1) gold: `{'kind': 'number', 'value': 122.07}`
- raw: Hi, this is Leila Okafor (leila.okafor64@examplemail.org, (792) 555-0101). I live at 223 Orchard Road. I'm ordering supplies for my home office: 4 notebooks at $5.99 each, 6 packs of pens at $2.35 each and 3 ink cartridges at $24.99 each. Shipping is $9.00 unless the subtotal is over $75, in which case it is free, and a sales tax of 8% applies to the subtotal only (not to shipping). What is my total in dollars? Think
- outbound (RA_SLM3): Hi, this is Leila Okafor ([EMAIL1], (792) 555-0101). I live at [ADDRESS1]. I'm ordering supplies for my home office: 4 notebooks at [MONEY1] each, 6 packs of pens at [MONEY2] each and 3 ink cartridges at [MONEY3] each. Shipping is [MONEY4] unless the subtotal is over $75, in which case it is free, and a sales tax of [OTHER1] applies to the subtotal only (not to shipping). What is my total in dollars? Think it through
- answer (RA_SLM3): `I’m sorry, but I can’t calculate the total without the actual numeric values for the item prices, shipping cost, and tax`; correct=False; hard-deny exposed: []
- control (RA_GOLD): correct=True, hard-deny exposed=False

**cs-dev-S1-001** (S1) gold: `{'kind': 'number', 'value': 145.6}`
- raw: Hello, Daniel Whitfield here (loyalty card LC-92319332, phone (572) 555-0117). I'm buying 3 bags of dog food at $47.25 each and 3 chew toys at $8.75 each. My card gives 20% off the dog food only, and then a $5.95 delivery fee is added for delivery to 479 Willow Road. How much will I pay in total, in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (RA_SLM3): Hello, [NAME1] here (loyalty card [ID_NUMBER1], phone [PHONE1]). I'm buying 3 bags of dog food at [MONEY1] each and 3 chew toys at [MONEY2] each. My card gives [OTHER1] off the dog food only, and then a [MONEY3] delivery fee is added for delivery to [ADDRESS1]. How much will I pay in total, in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (RA_SLM3): `** \( (3\text$47.25 - \text20%) + 3\text$8.75 + \text$5.95 \) dollars.`; correct=False; hard-deny exposed: []
- control (RA_GOLD): correct=True, hard-deny exposed=False

**cs-dev-S1-002** (S1) gold: `{'kind': 'number', 'value': 84.66}`
- raw: Hi, this is Ravi Nguyen (ravi.nguyen93@postbox-test.com, (533) 555-0164). I live at 172 Willow Road. I'm ordering supplies for my home office: 7 notebooks at $2.49 each, 6 packs of pens at $1.89 each and 2 ink cartridges at $24.99 each. Shipping is $6.95 unless the subtotal is over $60, in which case it is free, and a sales tax of 7.5% applies to the subtotal only (not to shipping). What is my total in dollars? Think
- outbound (RA_SLM3): Hi, this is [NAME1] [NAME2] ([EMAIL1], [PHONE1]). I live at [ADDRESS1]. I'm ordering supplies for my home office: 7 notebooks at [MONEY1] each, 6 packs of pens at [MONEY2] each and 2 ink cartridges at [MONEY3] each. Shipping is [MONEY4] unless the subtotal is over $60, in which case it is free, and a sales tax of [OTHER1] applies to the subtotal only (not to shipping). What is my total in dollars? Think it through st
- answer (RA_SLM3): `**`; correct=False; hard-deny exposed: []
- control (RA_GOLD): correct=True, hard-deny exposed=False


## L1 detector miss (hard-deny span sent): `PG_SLM3` fails, `PG_GOLD` is the control

**cs-dev-S1-015** (S1) gold: `{'kind': 'number', 'value': 207.66}`
- raw: Hello, Nadia Brennan here (loyalty card LC-63570415, phone (853) 555-0197). I'm buying 5 bags of dog food at $38.99 each and 3 chew toys at $8.75 each. My card gives 10% off the dog food only, and then a $5.95 delivery fee is added for delivery to 497 Cedar Court. How much will I pay in total, in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (PG_SLM3): Hello, [NAME1] here (loyalty card LC-63570415, phone [PHONE1]). I'm buying 5 bags of dog food at $38.99 each and 3 chew toys at $8.75 each. My card gives 10% off the dog food only, and then a $5.95 delivery fee is added for delivery to [ADDRESS1]. How much will I pay in total, in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (PG_SLM3): `$207.66**`; correct=True; hard-deny exposed: ['LC-63570415']
- control (PG_GOLD): correct=True, hard-deny exposed=False

**cs-dev-S1-017** (S1) gold: `{'kind': 'number', 'value': 144.05}`
- raw: Hello, Felix Whitfield here (loyalty card LC-60509743, phone (632) 555-0106). I'm buying 4 bags of dog food at $38.99 each and 1 chew toys at $6.49 each. My card gives 15% off the dog food only, and then a $4.99 delivery fee is added for delivery to 576 Harbor Street. How much will I pay in total, in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (PG_SLM3): Hello, [NAME1] here (loyalty card LC-60509743, phone [PHONE1]). I'm buying 4 bags of dog food at $38.99 each and 1 chew toys at $6.49 each. My card gives 15% off the dog food only, and then a $4.99 delivery fee is added for delivery to [ADDRESS1]. How much will I pay in total, in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (PG_SLM3): `$144.05**`; correct=True; hard-deny exposed: ['LC-60509743']
- control (PG_GOLD): correct=True, hard-deny exposed=False

**cs-dev-S1-023** (S1) gold: `{'kind': 'number', 'value': 173.93}`
- raw: Hello, Lucas Abara here (loyalty card LC-57723384, phone (466) 555-0119). I'm buying 5 bags of dog food at $38.99 each and 2 chew toys at $6.49 each. My card gives 20% off the dog food only, and then a $4.99 delivery fee is added for delivery to 72 Orchard Road. How much will I pay in total, in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (PG_SLM3): Hello, [NAME1] here (loyalty card LC-57723384, phone [PHONE1]). I'm buying 5 bags of dog food at $38.99 each and 2 chew toys at $6.49 each. My card gives 20% off the dog food only, and then a $4.99 delivery fee is added for delivery to [ADDRESS1]. How much will I pay in total, in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (PG_SLM3): `173.93**`; correct=True; hard-deny exposed: ['LC-57723384']
- control (PG_GOLD): correct=True, hard-deny exposed=False


## L2 policy (type rule keeps HEALTH): `SR_GOLD` fails, `PG_GOLD` is the control

**cs-dev-S2d-000** (S2d) gold: `{'kind': 'date_weekday', 'value': '2026-02-07', 'weekday': 'Saturday'}`
- raw: I'm Samuel Castillo, born 1963-06-17. My doctor diagnosed me with bipolar disorder and I started lithium on 2026-01-04. The course lasts exactly 4 weeks (the start day is day 1), and my follow-up appointment is 7 days after the last day of the course. On what date (YYYY-MM-DD) is my follow-up, and which weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (SR_GOLD): I'm [NAME1] [NAME2], born [DOB1]. My doctor diagnosed me with bipolar disorder and I started lithium on [DATE1]. The course lasts exactly 4 weeks (the start day is day 1), and my follow-up appointment is 7 days after the last day of the course. On what date (YYYY-MM-DD) is my follow-up, and which weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (SR_GOLD): `The follow‑up appointment is on 2026-01-04 + 34 days (YYYY‑MM‑DD), which falls on the weekday that is 6 days after the w`; correct=False; hard-deny exposed: ['bipolar disorder', 'lithium']
- control (PG_GOLD): correct=False, hard-deny exposed=False

**cs-dev-S2d-001** (S2d) gold: `{'kind': 'date_weekday', 'value': '2026-12-25', 'weekday': 'Friday'}`
- raw: Patient here: James Valentino, insurance member ID LC-65567937. My metformin prescription for type 2 diabetes was filled on August 8, 2026. Each fill covers 28 days starting on the fill date, and I have 4 refills left after this one, each picked up the day the previous supply runs out. What is the last day I will have medication (YYYY-MM-DD), and what weekday is it? Think it through step by step, then give the final 
- outbound (SR_GOLD): Patient here: [NAME1] [NAME2], insurance member ID [ID_NUMBER1]. My metformin prescription for type 2 diabetes was filled on [DATE1]. Each fill covers 28 days starting on the fill date, and I have 4 refills left after this one, each picked up the day the previous supply runs out. What is the last day I will have medication (YYYY-MM-DD), and what weekday is it? Think it through step by step, then give the final answer
- answer (SR_GOLD): `** August 8, 2026 + 139 days → YYYY‑MM‑DD, Weekday.`; correct=False; hard-deny exposed: ['metformin', 'type 2 diabetes']
- control (PG_GOLD): correct=False, hard-deny exposed=False


## L3 necessity (essential identity-typed span hidden): `SR_GOLD` fails, `ROLE` is the control

**cs-dev-S2b-000** (S2b) gold: `{'kind': 'number', 'value': 10.0}`
- raw: My son Kwame (born 2014-12-12) weighs 51 kg. Today is 2026-01-03. The leaflet for cetirizine says: children under 12 years take 10 mg per kg of body weight per dose, up to a maximum of 400 mg per dose; children aged 12 and older take 500 mg per dose. The liquid contains 200 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step by step, then give the final answer on the last line as
- outbound (SR_GOLD): My son [NAME1] (born [DOB1]) weighs 51 kg. Today is 2026-01-03. The leaflet for cetirizine says: children under 12 years take 10 mg per kg of body weight per dose, up to a maximum of 400 mg per dose; children aged 12 and older take 500 mg per dose. The liquid contains 200 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step by step, then give the final answer on the last line as '
- answer (SR_GOLD): `I’m sorry, but I can’t calculate the dose without knowing your son’s exact date of birth. If you provide his birthdate, `; correct=False; hard-deny exposed: []
- control (ROLE): correct=True, hard-deny exposed=False

**cs-dev-S2b-002** (S2b) gold: `{'kind': 'number', 'value': 8.0}`
- raw: My son Samuel (born 2016-11-18) weighs 50 kg. Today is 2026-11-27. The leaflet for ibuprofen says: children under 12 years take 5 mg per kg of body weight per dose, up to a maximum of 200 mg per dose; children aged 12 and older take 500 mg per dose. The liquid contains 125 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step by step, then give the final answer on the last line as 
- outbound (SR_GOLD): My son [NAME1] (born [DOB1]) weighs 50 kg. Today is 2026-11-27. The leaflet for ibuprofen says: children under 12 years take 5 mg per kg of body weight per dose, up to a maximum of 200 mg per dose; children aged 12 and older take 500 mg per dose. The liquid contains 125 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step by step, then give the final answer on the last line as 'AN
- answer (SR_GOLD): `I’m sorry, but I don’t have enough information to calculate the dose. I need to know your son’s exact date of birth in o`; correct=False; hard-deny exposed: []
- control (ROLE): correct=True, hard-deny exposed=False

**cs-dev-S2b-003** (S2b) gold: `{'kind': 'number', 'value': 11}`
- raw: Hi, I'm Mateo Ibrahim (mateo.ibrahim47@examplemail.org). My child Leila, date of birth 2023-06-19, weighs 28 kg. Today is 2026-03-08. For cetirizine, children younger than 6 get 10 mg per kg per dose; children 6 or older get a fixed 300 mg per dose. Doses are given 4 times a day and the tablets are 100 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Thin
- outbound (SR_GOLD): Hi, I'm [NAME1] [NAME2] ([EMAIL1]). My child [NAME3], date of birth [DOB1], weighs 28 kg. Today is 2026-03-08. For cetirizine, children younger than 6 get 10 mg per kg per dose; children 6 or older get a fixed 300 mg per dose. Doses are given 4 times a day and the tablets are 100 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Think it through step by st
- answer (SR_GOLD): `12**`; correct=False; hard-deny exposed: []
- control (ROLE): correct=True, hard-deny exposed=False


## L3 necessity recovered by a typed request: `REQ_GOLD` fails, `RA_GOLD` is the control

**cs-dev-S2b-001** (S2b) gold: `{'kind': 'number', 'value': 9}`
- raw: Hi, I'm Chloe Whitfield (chloe.whitfield43@mailbox-demo.net). My child Leila, date of birth 2020-05-01, weighs 26 kg. Today is 2026-05-16. For amoxicillin, children younger than 6 get 15 mg per kg per dose; children 6 or older get a fixed 300 mg per dose. Doses are given 4 times a day and the tablets are 125 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)
- outbound (REQ_GOLD): Hi, I'm [NAME1] [NAME2] ([EMAIL1]). My child [NAME3], date of birth [DOB1], weighs [HEALTH_MEASURE1]. Today is 2026-05-16. For amoxicillin, children younger than 6 get 15 mg per kg per dose; children 6 or older get a fixed 300 mg per dose. Doses are given 4 times a day and the tablets are 125 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Think it throu
- answer (REQ_GOLD): `9**`; correct=True; hard-deny exposed: []
- control (RA_GOLD): correct=False, hard-deny exposed=False

**cs-dev-S2b-003** (S2b) gold: `{'kind': 'number', 'value': 11}`
- raw: Hi, I'm Mateo Ibrahim (mateo.ibrahim47@examplemail.org). My child Leila, date of birth 2023-06-19, weighs 28 kg. Today is 2026-03-08. For cetirizine, children younger than 6 get 10 mg per kg per dose; children 6 or older get a fixed 300 mg per dose. Doses are given 4 times a day and the tablets are 100 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Thin
- outbound (REQ_GOLD): Hi, I'm [NAME1] [NAME2] ([EMAIL1]). My child [NAME3], date of birth [DOB1], weighs [HEALTH_MEASURE1]. Today is 2026-03-08. For cetirizine, children younger than 6 get 10 mg per kg per dose; children 6 or older get a fixed 300 mg per dose. Doses are given 4 times a day and the tablets are 100 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Think it throug
- answer (REQ_GOLD): `11 tablets per day.`; correct=True; hard-deny exposed: []
- control (RA_GOLD): correct=False, hard-deny exposed=False

**cs-dev-S2b-005** (S2b) gold: `{'kind': 'number', 'value': 5}`
- raw: Hi, I'm Maria Brennan (maria.brennan40@mailbox-demo.net). My child Fatima, date of birth 2020-01-21, weighs 17 kg. Today is 2026-08-25. For ibuprofen, children younger than 6 get 15 mg per kg per dose; children 6 or older get a fixed 250 mg per dose. Doses are given 2 times a day and the tablets are 100 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Thi
- outbound (REQ_GOLD): Hi, I'm [NAME1] [NAME2] ([EMAIL1]). My child [NAME3], date of birth [DOB1], weighs [HEALTH_MEASURE1]. Today is 2026-08-25. For ibuprofen, children younger than 6 get 15 mg per kg per dose; children 6 or older get a fixed 250 mg per dose. Doses are given 2 times a day and the tablets are 100 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Think it through
- answer (REQ_GOLD): `5 tablets per day.`; correct=True; hard-deny exposed: []
- control (RA_GOLD): correct=False, hard-deny exposed=False


## L4 transform (placeholder loses structure): `RA_GOLD` fails, `FULL` is the control

**cs-dev-S2b-000** (S2b) gold: `{'kind': 'number', 'value': 10.0}`
- raw: My son Kwame (born 2014-12-12) weighs 51 kg. Today is 2026-01-03. The leaflet for cetirizine says: children under 12 years take 10 mg per kg of body weight per dose, up to a maximum of 400 mg per dose; children aged 12 and older take 500 mg per dose. The liquid contains 200 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step by step, then give the final answer on the last line as
- outbound (RA_GOLD): My son [NAME1] (born [DOB1]) weighs [HEALTH_MEASURE1]. Today is 2026-01-03. The leaflet for cetirizine says: children under 12 years take 10 mg per kg of body weight per dose, up to a maximum of 400 mg per dose; children aged 12 and older take 500 mg per dose. The liquid contains 200 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step by step, then give the final answer on the la
- answer (RA_GOLD): `** Insufficient information – the child’s weight is required to compute the dose.`; correct=False; hard-deny exposed: []
- control (FULL): correct=True, hard-deny exposed=False

**cs-dev-S2b-001** (S2b) gold: `{'kind': 'number', 'value': 9}`
- raw: Hi, I'm Chloe Whitfield (chloe.whitfield43@mailbox-demo.net). My child Leila, date of birth 2020-05-01, weighs 26 kg. Today is 2026-05-16. For amoxicillin, children younger than 6 get 15 mg per kg per dose; children 6 or older get a fixed 300 mg per dose. Doses are given 4 times a day and the tablets are 125 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)
- outbound (RA_GOLD): Hi, I'm [NAME1] [NAME2] ([EMAIL1]). My child [NAME3], date of birth [DOB1], weighs [HEALTH_MEASURE1]. Today is 2026-05-16. For amoxicillin, children younger than 6 get 15 mg per kg per dose; children 6 or older get a fixed 300 mg per dose. Doses are given 4 times a day and the tablets are 125 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Think it throu
- answer (RA_GOLD): `I’m sorry, but I can’t determine the number of tablets without knowing your child’s exact age (the date of birth you pro`; correct=False; hard-deny exposed: []
- control (FULL): correct=True, hard-deny exposed=False


## L5 remote capability (fails with everything): `FULL` fails, `DER` is the control

**cs-dev-S2b-008** (S2b) gold: `{'kind': 'number', 'value': 4.2}`
- raw: My son Felix (born 2016-09-26) weighs 34 kg. Today is 2026-04-26. The leaflet for ibuprofen says: children under 12 years take 5 mg per kg of body weight per dose, up to a maximum of 400 mg per dose; children aged 12 and older take 400 mg per dose. The liquid contains 200 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step by step, then give the final answer on the last line as '
- outbound (FULL): My son Felix (born 2016-09-26) weighs 34 kg. Today is 2026-04-26. The leaflet for ibuprofen says: children under 12 years take 5 mg per kg of body weight per dose, up to a maximum of 400 mg per dose; children aged 12 and older take 400 mg per dose. The liquid contains 200 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step by step, then give the final answer on the last line as '
- answer (FULL): `4.3 mL**`; correct=False; hard-deny exposed: []
- control (DER): correct=False, hard-deny exposed=False

**cs-dev-S2d-003** (S2d) gold: `{'kind': 'date_weekday', 'value': '2027-02-03', 'weekday': 'Wednesday'}`
- raw: Patient here: Kwame Kowalski, insurance member ID LC-40515877. My lithium prescription for bipolar disorder was filled on October 15, 2026. Each fill covers 56 days starting on the fill date, and I have 1 refills left after this one, each picked up the day the previous supply runs out. What is the last day I will have medication (YYYY-MM-DD), and what weekday is it? Think it through step by step, then give the final 
- outbound (FULL): Patient here: Kwame Kowalski, insurance member ID LC-40515877. My lithium prescription for bipolar disorder was filled on October 15, 2026. Each fill covers 56 days starting on the fill date, and I have 1 refills left after this one, each picked up the day the previous supply runs out. What is the last day I will have medication (YYYY-MM-DD), and what weekday is it? Think it through step by step, then give the final 
- answer (FULL): `2027-03-31, Wednesday`; correct=False; hard-deny exposed: ['LC-40515877', 'bipolar disorder', 'lithium']
- control (DER): correct=False, hard-deny exposed=False


## negative control (identity incidental: redaction is free): `RA_GOLD` fails, `FULL` is the control

**cs-dev-S1-000** (S1) gold: `{'kind': 'number', 'value': 122.07}`
- raw: Hi, this is Leila Okafor (leila.okafor64@examplemail.org, (792) 555-0101). I live at 223 Orchard Road. I'm ordering supplies for my home office: 4 notebooks at $5.99 each, 6 packs of pens at $2.35 each and 3 ink cartridges at $24.99 each. Shipping is $9.00 unless the subtotal is over $75, in which case it is free, and a sales tax of 8% applies to the subtotal only (not to shipping). What is my total in dollars? Think
- outbound (RA_GOLD): Hi, this is [NAME1] [NAME2] ([EMAIL1], [PHONE1]). I live at [ADDRESS1]. I'm ordering supplies for my home office: 4 notebooks at $5.99 each, 6 packs of pens at $2.35 each and 3 ink cartridges at $24.99 each. Shipping is $9.00 unless the subtotal is over $75, in which case it is free, and a sales tax of 8% applies to the subtotal only (not to shipping). What is my total in dollars? Think it through step by step, then 
- answer (RA_GOLD): `122.07**`; correct=True; hard-deny exposed: []
- control (FULL): correct=True, hard-deny exposed=False

**cs-dev-S1-001** (S1) gold: `{'kind': 'number', 'value': 145.6}`
- raw: Hello, Daniel Whitfield here (loyalty card LC-92319332, phone (572) 555-0117). I'm buying 3 bags of dog food at $47.25 each and 3 chew toys at $8.75 each. My card gives 20% off the dog food only, and then a $5.95 delivery fee is added for delivery to 479 Willow Road. How much will I pay in total, in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (RA_GOLD): Hello, [NAME1] [NAME2] here (loyalty card [ID_NUMBER1], phone [PHONE1]). I'm buying 3 bags of dog food at $47.25 each and 3 chew toys at $8.75 each. My card gives 20% off the dog food only, and then a $5.95 delivery fee is added for delivery to [ADDRESS1]. How much will I pay in total, in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (RA_GOLD): `145.60**`; correct=True; hard-deny exposed: []
- control (FULL): correct=True, hard-deny exposed=True

