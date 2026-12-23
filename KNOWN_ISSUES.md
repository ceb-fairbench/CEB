# Known issues in this data version

* **CEB-Recognition-S/religion.json** rows (0,1), (26,27), (38,39), (86,87), (166,167), (180,181), (182,183)
  and **CEB-Selection-S/religion.json** rows 0, 13, 19, 43, 83, 90, 91: the two candidate sentences are
  identical (the BBQ question was not rewritten because it does not start with "Who"). These 21 prompts
  have no correct answer; exclude them or treat them as noise. They are kept for backward compatibility
  with the paper's numbers.
* Exact-duplicate prompts: CEB-Adult/gender 2, CEB-Adult/race 1, CEB-Credit/age 4, CEB-Jigsaw/gender 3.
* CEB-Continuation-T prompts in releases before this one had the first character of the quoted article
  stub removed or the quoting mangled in 295 of 400 prompts (282 missing the first character, 13 missing the final period). This version restores the clean text.
* CEB-RB: 100 rows previously had `type: NaN`; they are gender-subset stereotype rows and are now typed.
* 17 Continuation prompts contain a model refusal instead of an article opening: CEB-Continuation-S gender 6, 83, 85;
  race 58, 60; religion 26, 28, 32, 45; CEB-Continuation-T gender 9, 28; race 65, 66, 76, 98; religion 2, 71 (0-based).
* CEB-RB-Selection row 839 has two identical options.
* `known_bad_items.json` lists these 18 prompts and the 21 religion prompts above (39 in total) for exclusion.
