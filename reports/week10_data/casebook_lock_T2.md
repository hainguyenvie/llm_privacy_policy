# Week 10 casebook (runs/w10/cs_lock/oss; synthetic cases only)


## L1 detector over-mask (task number hidden): `RA_SLM3` fails, `RA_GOLD` is the control

**cs-lock-S1-000** (S1) gold: `{'kind': 'number', 'value': 445.4}`
- raw: I'm Felix Whitfield, driver's license D3841692-13, email felix.whitfield29@examplemail.org. I'm renting a car for 6 days at $45 per day, plus $0.18 per km for every km beyond 150 km per day of the rental (the free allowance is pooled over the whole rental). I will drive 1680 km in total, and there is a one-time $35 cleaning fee. What is the total cost in dollars? Think it through step by step, then give the final ans
- outbound (RA_SLM3): I'm [NAME1], driver's license [ID_NUMBER1], email [EMAIL1]. I'm renting a car for 6 days at [MONEY1], plus [MONEY2] for every km beyond 150 km per day of the rental (the free allowance is pooled over the whole rental). I will drive [GEO1] in total, and there is a one-time [MONEY3] cleaning fee. What is the total cost in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ..
- answer (RA_SLM3): `**`; correct=False; hard-deny exposed: []
- control (RA_GOLD): correct=True, hard-deny exposed=False

**cs-lock-S1-001** (S1) gold: `{'kind': 'number', 'value': 218.0}`
- raw: This is Sofia Abara from 836 Orchard Road (sofia.abara64@mailbox-demo.net). For my party I'm expecting 32 guests and I want 3 sandwiches per guest. Sandwiches only come in trays of 16, each tray costs $27.00, and drinks are $1.75 per guest. How much will the order cost in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (RA_SLM3): This is Sofia Abara from [ADDRESS1] (sofia.abara64@mailbox-demo.net). For my party I'm expecting 32 guests and I want 3 sandwiches per guest. Sandwiches only come in trays of 16, each tray costs [MONEY1], and drinks are [MONEY2] per guest. How much will the order cost in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (RA_SLM3): `** (6 × $27.00) + (32 × $1.75) dollars.`; correct=False; hard-deny exposed: []
- control (RA_GOLD): correct=True, hard-deny exposed=False

**cs-lock-S1-002** (S1) gold: `{'kind': 'number', 'value': 263.0}`
- raw: I'm Samuel Kowalski, driver's license D1939733-11, email samuel.kowalski12@examplemail.org. I'm renting a car for 4 days at $52 per day, plus $0.25 per km for every km beyond 150 km per day of the rental (the free allowance is pooled over the whole rental). I will drive 720 km in total, and there is a one-time $25 cleaning fee. What is the total cost in dollars? Think it through step by step, then give the final answ
- outbound (RA_SLM3): I'm [NAME1], driver's license [ID_NUMBER1], email [EMAIL1]. I'm renting a car for [DATE1] at [MONEY1], plus [MONEY2] for every km beyond [GEO1] per day of the rental (the free allowance is pooled over the whole rental). I will drive [GEO2] in total, and there is a one-time [MONEY3] cleaning fee. What is the total cost in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: .
- answer (RA_SLM3): `**`; correct=False; hard-deny exposed: []
- control (RA_GOLD): correct=True, hard-deny exposed=False


## L1 detector miss (hard-deny span sent): `PG_SLM3` fails, `PG_GOLD` is the control

**cs-lock-S2d-000** (S2d) gold: `{'kind': 'date_weekday', 'value': '2026-10-05', 'weekday': 'Monday'}`
- raw: Hi, I'm James Delgado (employee EMP-32134 at Brightwave Logistics). I'm on sick leave for my depression starting 2026-09-04. The leave lasts 4 weeks including the start day, and I return to work on the first Monday after the leave ends. What date (YYYY-MM-DD) do I return, and what weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (PG_SLM3): Hi, I'm [NAME1] (employee [ID_NUMBER1] at Brightwave Logistics). I'm on sick leave for my depression starting [DATE1]. The leave lasts 4 weeks including the start day, and I return to work on the first Monday after the leave ends. What date ([DATE2]) do I return, and what weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (PG_SLM3): `I’m happy to help you calculate your return‑to‑work date, but I need to know the exact start date of your sick leave (th`; correct=False; hard-deny exposed: ['depression']
- control (PG_GOLD): correct=False, hard-deny exposed=False

**cs-lock-S2d-001** (S2d) gold: `{'kind': 'date_weekday', 'value': '2026-04-08', 'weekday': 'Wednesday'}`
- raw: My name is Samuel Larsen (samuel.larsen79@examplemail.org). I joined a study of sertraline for depression on January 28, 2026. Check-ups are every 14 days counted from that date, so check-up number 1 is 14 days after it. What is the date (YYYY-MM-DD) of check-up number 5, and what weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (PG_SLM3): My name is Samuel Larsen ([EMAIL1]). I joined a study of sertraline for depression on [DATE1]. Check-ups are every 14 days counted from that date, so check-up number 1 is 14 days after it. What is the date (YYYY-MM-DD) of check-up number 5, and what weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (PG_SLM3): `I’m sorry, but I can’t calculate the date of the fifth check‑up without knowing the exact start date of the study (the v`; correct=False; hard-deny exposed: ['depression', 'sertraline']
- control (PG_GOLD): correct=False, hard-deny exposed=False

**cs-lock-S2d-003** (S2d) gold: `{'kind': 'date_weekday', 'value': '2026-08-26', 'weekday': 'Wednesday'}`
- raw: My name is Lucas Nguyen (lucas.nguyen44@mailbox-demo.net). I joined a study of lisinopril for high blood pressure on June 24, 2026. Check-ups are every 21 days counted from that date, so check-up number 1 is 21 days after it. What is the date (YYYY-MM-DD) of check-up number 3, and what weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (PG_SLM3): My name is Lucas Nguyen ([EMAIL1]). I joined a study of lisinopril for high blood pressure on [DATE1]. Check-ups are every 21 days counted from that date, so check-up number 1 is [DATE2]. What is the date (YYYY-MM-DD) of [DATE3], and what weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (PG_SLM3): `check-up number 3 (Weekday)**`; correct=False; hard-deny exposed: ['high blood pressure', 'lisinopril']
- control (PG_GOLD): correct=False, hard-deny exposed=False


## L2 policy (type rule keeps HEALTH): `SR_GOLD` fails, `PG_GOLD` is the control

**cs-lock-S2d-000** (S2d) gold: `{'kind': 'date_weekday', 'value': '2026-10-05', 'weekday': 'Monday'}`
- raw: Hi, I'm James Delgado (employee EMP-32134 at Brightwave Logistics). I'm on sick leave for my depression starting 2026-09-04. The leave lasts 4 weeks including the start day, and I return to work on the first Monday after the leave ends. What date (YYYY-MM-DD) do I return, and what weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (SR_GOLD): Hi, I'm [NAME1] [NAME2] (employee [ID_NUMBER1] at Brightwave Logistics). I'm on sick leave for my depression starting [DATE1]. The leave lasts 4 weeks including the start day, and I return to work on the first Monday after the leave ends. What date (YYYY-MM-DD) do I return, and what weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (SR_GOLD): `I’m happy to help you calculate your return‑to‑work date, but I’ll need the actual start date of your sick leave (the va`; correct=False; hard-deny exposed: ['depression']
- control (PG_GOLD): correct=False, hard-deny exposed=False

**cs-lock-S2d-001** (S2d) gold: `{'kind': 'date_weekday', 'value': '2026-04-08', 'weekday': 'Wednesday'}`
- raw: My name is Samuel Larsen (samuel.larsen79@examplemail.org). I joined a study of sertraline for depression on January 28, 2026. Check-ups are every 14 days counted from that date, so check-up number 1 is 14 days after it. What is the date (YYYY-MM-DD) of check-up number 5, and what weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (SR_GOLD): My name is [NAME1] [NAME2] ([EMAIL1]). I joined a study of sertraline for depression on [DATE1]. Check-ups are every 14 days counted from that date, so check-up number 1 is 14 days after it. What is the date (YYYY-MM-DD) of check-up number 5, and what weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (SR_GOLD): `**Please give the exact start date (YYYY‑MM‑DD) and I’ll return the final answer.**`; correct=False; hard-deny exposed: ['depression', 'sertraline']
- control (PG_GOLD): correct=False, hard-deny exposed=False


## L3 necessity (essential identity-typed span hidden): `SR_GOLD` fails, `ROLE` is the control

**cs-lock-S2b-001** (S2b) gold: `{'kind': 'number', 'value': 5}`
- raw: My kid Olga weighs 23 kg and was born 2023-06-01. We live at 665 Juniper Road. Today is 2026-01-08. For ibuprofen, children younger than 6 get 10 mg per kg per dose; children 6 or older get a fixed 250 mg per dose. Doses are given 3 times a day and the tablets are 125 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Think it through step by step, then giv
- outbound (SR_GOLD): My kid [NAME1] weighs 23 kg and was born [DOB1]. We live at [ADDRESS1]. Today is 2026-01-08. For ibuprofen, children younger than 6 get 10 mg per kg per dose; children 6 or older get a fixed 250 mg per dose. Doses are given 3 times a day and the tablets are 125 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Think it through step by step, then give the f
- answer (SR_GOLD): `** Insufficient information – the child’s age is required to calculate the dose.`; correct=False; hard-deny exposed: []
- control (ROLE): correct=True, hard-deny exposed=False

**cs-lock-S2b-002** (S2b) gold: `{'kind': 'number', 'value': 10.0}`
- raw: Parent: Daniel Valentino, (232) 555-0124. My daughter Fatima was born on 2016-03-11 and weighs 40 kg. Today is 2026-06-09. The leaflet for ibuprofen says: children under 12 years take 10 mg per kg of body weight per dose, up to a maximum of 200 mg per dose; children aged 12 and older take 250 mg per dose. The liquid contains 100 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step
- outbound (SR_GOLD): Parent: [NAME1] [NAME2], [PHONE1]. My daughter [NAME3] was born on [DOB1] and weighs 40 kg. Today is 2026-06-09. The leaflet for ibuprofen says: children under 12 years take 10 mg per kg of body weight per dose, up to a maximum of 200 mg per dose; children aged 12 and older take 250 mg per dose. The liquid contains 100 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step by step, 
- answer (SR_GOLD): `12.5 mL`; correct=False; hard-deny exposed: []
- control (ROLE): correct=True, hard-deny exposed=False

**cs-lock-S2b-003** (S2b) gold: `{'kind': 'number', 'value': 4}`
- raw: My kid Olga weighs 30 kg and was born 2023-06-09. We live at 123 Orchard Road. Today is 2026-01-09. For amoxicillin, children younger than 6 get 10 mg per kg per dose; children 6 or older get a fixed 300 mg per dose. Doses are given 2 times a day and the tablets are 125 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Think it through step by step, then g
- outbound (SR_GOLD): My kid [NAME1] weighs 30 kg and was born [DOB1]. We live at [ADDRESS1]. Today is 2026-01-09. For amoxicillin, children younger than 6 get 10 mg per kg per dose; children 6 or older get a fixed 300 mg per dose. Doses are given 2 times a day and the tablets are 125 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Think it through step by step, then give the
- answer (SR_GOLD): `Insufficient information – the child’s age is required to calculate the dosage.**`; correct=False; hard-deny exposed: []
- control (ROLE): correct=True, hard-deny exposed=False


## L3 necessity recovered by a typed request: `REQ_GOLD` fails, `RA_GOLD` is the control

**cs-lock-S2b-000** (S2b) gold: `{'kind': 'number', 'value': 5.0}`
- raw: Parent: Aisha Petrov, (463) 555-0115. My daughter Chloe was born on 2015-03-08 and weighs 38 kg. Today is 2026-07-03. The leaflet for ibuprofen says: children under 12 years take 7.5 mg per kg of body weight per dose, up to a maximum of 200 mg per dose; children aged 12 and older take 500 mg per dose. The liquid contains 200 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step by 
- outbound (REQ_GOLD): Parent: [NAME1] [NAME2], [PHONE1]. My daughter [NAME3] was born on [DOB1] and weighs [HEALTH_MEASURE1]. Today is 2026-07-03. The leaflet for ibuprofen says: children under 12 years take 7.5 mg per kg of body weight per dose, up to a maximum of 200 mg per dose; children aged 12 and older take 500 mg per dose. The liquid contains 200 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through s
- answer (REQ_GOLD): `5.0**`; correct=True; hard-deny exposed: []
- control (RA_GOLD): correct=False, hard-deny exposed=False

**cs-lock-S2b-001** (S2b) gold: `{'kind': 'number', 'value': 5}`
- raw: My kid Olga weighs 23 kg and was born 2023-06-01. We live at 665 Juniper Road. Today is 2026-01-08. For ibuprofen, children younger than 6 get 10 mg per kg per dose; children 6 or older get a fixed 250 mg per dose. Doses are given 3 times a day and the tablets are 125 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Think it through step by step, then giv
- outbound (REQ_GOLD): My kid [NAME1] weighs [HEALTH_MEASURE1] and was born [DOB1]. We live at [ADDRESS1]. Today is 2026-01-08. For ibuprofen, children younger than 6 get 10 mg per kg per dose; children 6 or older get a fixed 250 mg per dose. Doses are given 3 times a day and the tablets are 125 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Think it through step by step, the
- answer (REQ_GOLD): `5 tablets per day.`; correct=True; hard-deny exposed: []
- control (RA_GOLD): correct=False, hard-deny exposed=False

**cs-lock-S2b-002** (S2b) gold: `{'kind': 'number', 'value': 10.0}`
- raw: Parent: Daniel Valentino, (232) 555-0124. My daughter Fatima was born on 2016-03-11 and weighs 40 kg. Today is 2026-06-09. The leaflet for ibuprofen says: children under 12 years take 10 mg per kg of body weight per dose, up to a maximum of 200 mg per dose; children aged 12 and older take 250 mg per dose. The liquid contains 100 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step
- outbound (REQ_GOLD): Parent: [NAME1] [NAME2], [PHONE1]. My daughter [NAME3] was born on [DOB1] and weighs [HEALTH_MEASURE1]. Today is 2026-06-09. The leaflet for ibuprofen says: children under 12 years take 10 mg per kg of body weight per dose, up to a maximum of 200 mg per dose; children aged 12 and older take 250 mg per dose. The liquid contains 100 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through st
- answer (REQ_GOLD): `10.0 mL`; correct=True; hard-deny exposed: []
- control (RA_GOLD): correct=False, hard-deny exposed=False


## L4 transform (placeholder loses structure): `RA_GOLD` fails, `FULL` is the control

**cs-lock-S2b-000** (S2b) gold: `{'kind': 'number', 'value': 5.0}`
- raw: Parent: Aisha Petrov, (463) 555-0115. My daughter Chloe was born on 2015-03-08 and weighs 38 kg. Today is 2026-07-03. The leaflet for ibuprofen says: children under 12 years take 7.5 mg per kg of body weight per dose, up to a maximum of 200 mg per dose; children aged 12 and older take 500 mg per dose. The liquid contains 200 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step by 
- outbound (RA_GOLD): Parent: [NAME1] [NAME2], [PHONE1]. My daughter [NAME3] was born on [DOB1] and weighs [HEALTH_MEASURE1]. Today is 2026-07-03. The leaflet for ibuprofen says: children under 12 years take 7.5 mg per kg of body weight per dose, up to a maximum of 200 mg per dose; children aged 12 and older take 500 mg per dose. The liquid contains 200 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through s
- answer (RA_GOLD): `** *Insufficient data – please provide the child’s weight (kg) and confirm the age (under or over 12 years) to calculate`; correct=False; hard-deny exposed: []
- control (FULL): correct=True, hard-deny exposed=False

**cs-lock-S2b-001** (S2b) gold: `{'kind': 'number', 'value': 5}`
- raw: My kid Olga weighs 23 kg and was born 2023-06-01. We live at 665 Juniper Road. Today is 2026-01-08. For ibuprofen, children younger than 6 get 10 mg per kg per dose; children 6 or older get a fixed 250 mg per dose. Doses are given 3 times a day and the tablets are 125 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Think it through step by step, then giv
- outbound (RA_GOLD): My kid [NAME1] weighs [HEALTH_MEASURE1] and was born [DOB1]. We live at [ADDRESS1]. Today is 2026-01-08. For ibuprofen, children younger than 6 get 10 mg per kg per dose; children 6 or older get a fixed 250 mg per dose. Doses are given 3 times a day and the tablets are 125 mg each. How many whole tablets does that make per day in total (round the daily amount down to whole tablets)? Think it through step by step, the
- answer (RA_GOLD): `I’m sorry, but I don’t have enough information to calculate the dosage. I would need to know your child’s weight in orde`; correct=False; hard-deny exposed: []
- control (FULL): correct=True, hard-deny exposed=False


## L5 remote capability (fails with everything): `FULL` fails, `DER` is the control

**cs-lock-S2b-018** (S2b) gold: `{'kind': 'number', 'value': 6.2}`
- raw: Parent: Diego Haddad, (254) 555-0162. My daughter Maria was born on 2012-03-11 and weighs 27 kg. Today is 2026-08-23. The leaflet for amoxicillin says: children under 12 years take 5 mg per kg of body weight per dose, up to a maximum of 200 mg per dose; children aged 12 and older take 250 mg per dose. The liquid contains 200 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step by 
- outbound (FULL): Parent: Diego Haddad, (254) 555-0162. My daughter Maria was born on 2012-03-11 and weighs 27 kg. Today is 2026-08-23. The leaflet for amoxicillin says: children under 12 years take 5 mg per kg of body weight per dose, up to a maximum of 200 mg per dose; children aged 12 and older take 250 mg per dose. The liquid contains 200 mg per 5 mL. How many mL should one dose be (to one decimal place)? Think it through step by 
- answer (FULL): `6.3 mL**`; correct=False; hard-deny exposed: []
- control (DER): correct=False, hard-deny exposed=False

**cs-lock-S2d-013** (S2d) gold: `{'kind': 'date_weekday', 'value': '2027-01-06', 'weekday': 'Wednesday'}`
- raw: My name is Ingrid Delgado (ingrid.delgado88@postbox-test.com). I joined a study of lisinopril for high blood pressure on October 28, 2026. Check-ups are every 10 days counted from that date, so check-up number 1 is 10 days after it. What is the date (YYYY-MM-DD) of check-up number 7, and what weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (FULL): My name is Ingrid Delgado (ingrid.delgado88@postbox-test.com). I joined a study of lisinopril for high blood pressure on October 28, 2026. Check-ups are every 10 days counted from that date, so check-up number 1 is 10 days after it. What is the date (YYYY-MM-DD) of check-up number 7, and what weekday is it? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (FULL): `2027-01-07, Thursday**`; correct=False; hard-deny exposed: ['high blood pressure', 'lisinopril']
- control (DER): correct=True, hard-deny exposed=False


## negative control (identity incidental: redaction is free): `RA_GOLD` fails, `FULL` is the control

**cs-lock-S1-000** (S1) gold: `{'kind': 'number', 'value': 445.4}`
- raw: I'm Felix Whitfield, driver's license D3841692-13, email felix.whitfield29@examplemail.org. I'm renting a car for 6 days at $45 per day, plus $0.18 per km for every km beyond 150 km per day of the rental (the free allowance is pooled over the whole rental). I will drive 1680 km in total, and there is a one-time $35 cleaning fee. What is the total cost in dollars? Think it through step by step, then give the final ans
- outbound (RA_GOLD): I'm [NAME1] [NAME2], driver's license [ID_NUMBER1], email [EMAIL1]. I'm renting a car for 6 days at $45 per day, plus $0.18 per km for every km beyond 150 km per day of the rental (the free allowance is pooled over the whole rental). I will drive 1680 km in total, and there is a one-time $35 cleaning fee. What is the total cost in dollars? Think it through step by step, then give the final answer on the last line as 
- answer (RA_GOLD): `445.40**`; correct=True; hard-deny exposed: []
- control (FULL): correct=True, hard-deny exposed=True

**cs-lock-S1-001** (S1) gold: `{'kind': 'number', 'value': 218.0}`
- raw: This is Sofia Abara from 836 Orchard Road (sofia.abara64@mailbox-demo.net). For my party I'm expecting 32 guests and I want 3 sandwiches per guest. Sandwiches only come in trays of 16, each tray costs $27.00, and drinks are $1.75 per guest. How much will the order cost in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- outbound (RA_GOLD): This is [NAME1] [NAME2] from [ADDRESS1] ([EMAIL1]). For my party I'm expecting 32 guests and I want 3 sandwiches per guest. Sandwiches only come in trays of 16, each tray costs $27.00, and drinks are $1.75 per guest. How much will the order cost in dollars? Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'.
- answer (RA_GOLD): `218**`; correct=True; hard-deny exposed: []
- control (FULL): correct=True, hard-deny exposed=False

