# Project Explanation — Simple Tanglish-la

Indha document unga project-a oru non-IT person-ku sollra maadhiri simple-a explain pannum.
Technical words vandha, pakkathulaye simple meaning-um irukkum.

## 1. Problem enna?

Oru driver long drive pogum podhu thoongi vizhundha accident aagum.
Adhukku munnadiye signs varum: kannu moodum, kottavi (yawn) varum.
Indha project-oda velai: **photo-va paathu, driver tired-a irukkaana-nu computer-a solla vaikuradhu.**

Simple-a sollanum-na: oru nalla friend pakkathula ukkandhu, "machi, kannu moodura, kottavi vidura,
konjam rest edu" nu sollra maadhiri. Andha friend velaya dhaan indha software seiyudhu.

## 2. Dataset na enna?

Dataset na **practice photos-oda collection**.
Oru kozhandhaikku "idhu poonai, idhu naai" nu photo kaatti solli kudukura maadhiri,
computer-ku neraya photo kaatti solli kudukkurom.

Namma dataset-la **2,900 photos**, 4 groups (classes):

| Class | Meaning | Photos |
|---|---|---|
| `Closed` | Kannu moodina photo | 726 |
| `Open` | Kannu thorandha photo | 726 |
| `no_yawn` | Kottavi vidaadha vaai | 725 |
| `yawn` | Kottavi vidura vaai | 723 |

Ellame almost equal-a irukku. Adhu nalladhu — oru class mattum adhigama irundha,
computer andha class-a mattum guess panna kathukkum. Idhukku peru **balanced dataset**.

## 3. Preprocessing na enna? (Photo-va ready pandradhu)

Photos ellame ore size-la illa. Sila perusu, sila chinnadhu, light-um vera vera.
Computer-ku kudukuradhukku munnadi ellathayum ore maadhiri ready pandrom:

1. **Resize 224x224** — ella photo-vayum ore size-ku maathuradhu.
   Exam paper ellarukkum ore size-la irukura maadhiri.
2. **Normalize 0-1** — photo-oda colour values 0-255 range-la irukkum.
   Adha 255-aala divide panni 0-1 range-ku maathuradhu.
   Yen? Chinna numbers-na computer seekiram, stable-a kathukkum.
3. **Augmentation** — irukkura photo-vaye konjam rotate panni, zoom panni,
   left-right flip panni, brightness maathi pudhu pudhu version create pandradhu.
   Yen? Driver eppovum straight-a camera-va paaka maatan. Thalai konjam thirumbi irukkum,
   light maarum. Andha ella situation-layum model work pannanum-na,
   training-laye andha variations-a kaatanum.
4. **Train / Validation / Test split** — photos-a 3 groups-a pirikuradhu:
   - **Train (70%)** — padikuradhukku. Textbook maadhiri.
   - **Validation (15%)** — practice test. Padichadhu correct-a nu naduvula check panna.
   - **Test (15%)** — final exam. Model idhu varaikkum paakave illaadha photos.
     Indha marks dhaan unmaiyana marks.

## 4. Model na enna? CNN na enna?

**Model** na photo-va paathu answer sollra oru "brain" maadhiri program.
**CNN (Convolutional Neural Network)** na photo paakuradhukku special-a design panna brain.

CNN photo-va eppadi paakkum?
- First layer: chinna lines, edges paakkum.
- Adutha layer: andha lines serndhu kannu shape, vaai shape nu puriyum.
- Last layer: "idhu moodina kannu" illa "idhu kottavi" nu decision edukkkum.

Oru manushan first kannu, mooku nu paathu aprom face-a purinjikura maadhiri dhaan.

Training na: model guess pannum, correct answer-oda compare pannum, thappu-na
konjam adjust pannum. Idhe velaya aayiram thadava seiyum. Slowly guess correct aagum.
Indha adjust pandra velaya seiyura method peru **Adam optimizer**.
"Evlo thappu pannen" nu measure pandra number peru **loss**. Loss koranja, model nalla kathukudhu-nu artham.

**Epoch** na: ella training photos-ayum oru full round paakuradhu. 10 epochs na 10 rounds padikuradhu.

## 5. Rendu models yen? Custom CNN vs MobileNetV2

Rendu students-a compare pandra maadhiri:

**Student 1 — Custom CNN:** Onnume theriyaadha student. Namma 2,900 photos vachu
mudhal-la irundhu ellame kathukuraan. Namma dhaan avanoda brain structure-a design pannen.

**Student 2 — MobileNetV2 (Transfer Learning):** Already crores of photos paathu
padicha experienced student. Avanukku kannu, face, shapes ellame already theriyum.
Namma avanukku namma 4 classes mattum solli kudukkurom.
Idhukku peru **transfer learning** — vera idathula kathukittadha inga use pandradhu.
Avanoda pazhaya knowledge-a maathama (**freeze** panni), kadaisi decision part mattum train pandrom.

Perumbaalum experienced student (MobileNetV2) dhaan adhiga marks vaanguvaan,
seekiramum padippaan. Aana rendu perayum test panni compare pandradhu dhaan project-oda oru mukkiyamana part.

## 6. Evaluation na enna? Marks eppadi paakuradhu?

- **Accuracy** — 100 test photos-la evlo correct? Example: 92 correct na 92% accuracy.
- **Confusion matrix** — oru table. Enga thappu pandraan-nu kaattum.
  Example: "yawn" photos-a "no_yawn" nu evlo thadava thappa sonnaan?
  Viva-la indha table-a explain panna theriyanum.
- **Precision / Recall** — rendu vera vera kelvi:
  - Precision: "Model 'yawn' nu sonna photos-la, unmaiyave evlo yawn?"
  - Recall: "Unmaiyana yawn photos-la, model evlo kandupudichaan?"
- **Training curves (graphs)** — epoch pogap poga accuracy yerudha, loss koraiyudha-nu kaattum.
  Train accuracy mattum yeri, validation accuracy yerala-na model **overfit** aagudhu-nu artham:
  textbook answers-a manapaadam pannitaan, pudhu kelvi vandha theriyaadhu.
- **Generalization** — pudhu, paakave illaadha photos-layum correct-a sollra ability.
  Adhu dhaan real use-ku mukkiyam.

## 7. Decision Fusion — 3-level fatigue

Model photo paathu class sollum. Aana driver-ku thevai "naan tired-a?" ngra answer.
Adhukku class-a **fatigue level**-a maathurom. Idhukku dhaan **decision fusion** nu peru:

| Level | Peru | Eppo varum | Enna pannanum |
|---|---|---|---|
| 0 | **Alert** | Kannu thorandhu irukku + kottavi illa | Safe-a drive pannalam |
| 1 | **Mild Fatigue** | Kottavi varudhu | Konjam break edu, thanni kudi |
| 2 | **Severe Fatigue** | Kannu moodiduchu | Udane safe-a niruthi rest edu |

Logic simple: kottavi na warning. Kannu moodina danger. Adhaan Closed-ku highest level.

## 8. Fatigue Progression Curve na enna?

Real life-la driver oru second-la thoonga maatan. Slow-a tired aavaan:
first alert, aprom kottavi, aprom kannu moodum.

Adha kaatta, oru **simulated session** create pannen: test photos-a oru order-la arrange panni
(alert photos, aprom yawn photos, aprom closed photos), ovvoru photo-kum model enna solludhu-nu paathu,
10-10 photos-a group panni average fatigue level-a graph-la plot pannen.
Graph 0-la irundhu 1-ku, aprom 2-ku yeruradha paakalaam.
**Alert -> Mild -> Severe** transition enga nadakudhu-nu graph clear-a kaattum.

Note: indha session order simulated (naama arrange pannen), aana photos-um
model predictions-um real. Viva-la idha honest-a sollanum.

## 9. Deployment na enna? Streamlit app

Model train panna mattum podhaadhu, use panna mudiyanum.
Adhukku oru chinna website maadhiri app (**Streamlit**) build pannen:
photo upload pannunga, app class-um fatigue level-um sollum.
`streamlit run app.py` nu run panna browser-la open aagum.

## 10. Full flow oru line-la

Photo -> 224x224 resize -> 0-1 normalize -> model paakkum -> class (Closed/Open/no_yawn/yawn)
-> fatigue level (0/1/2) -> driver-ku warning.

## 11. Limitations (honest-a sollanum)

- Closed/Open photos kannu close-up (eye crops). Yawn/no_yawn photos car-la full face. Night time, sunglasses, mask — idhellam systematic-a test pannala.
- Oru photo vachu decision edukkurom. Real car-la video-la continuous-a paakanum;
  oru blink-ku kannu moodum, adhu thoonguradhu illa. Adhukku time-based logic thevai.
- Namma training CPU-la limited epochs. Colab GPU-la innum adhiga epochs train panna accuracy innum improve aagalam.
- Idhu oru student project / prototype. Real car safety system-ku innum neraya testing thevai.

## 12. Viva-la kekka koodiya simple kelvigal

`docs/VIVA_TOPICS.md` paarunga — ella kelvikum simple answer irukku.

## 13. Namma real results (measured, guess illa)

| Model | Test accuracy | Training time |
|---|---|---|
| Custom CNN | 62.99% | 596 seconds (5 epochs, early stopping) |
| **MobileNetV2** | **91.26%** | **394 seconds (8 epochs)** |

Simple-a: experienced student (MobileNetV2) 91 marks, pudhu student (Custom CNN)
63 marks. MobileNetV2 kannu open/close-a almost perfect-a kandupudikkum
(Closed recall 100%). Konjam kashtam yawn vs no_yawn dhaan — sila kottavi
photos-a normal face nu nenachidum. Adhaan next improve panna vendiya area.
