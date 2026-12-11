import { describe, expect, it } from "vitest";
import { parseCitationIds, splitCitationText } from "./citations";

describe("parseCitationIds", () => {
  it("parses single ids and comma lists", () => {
    expect(parseCitationIds("C3")).toEqual(["C3"]);
    expect(parseCitationIds("C1, C4")).toEqual(["C1", "C4"]);
  });

  it("expands en dash, em dash and hyphen ranges", () => {
    expect(parseCitationIds("C1–C4")).toEqual(["C1", "C2", "C3", "C4"]);
    expect(parseCitationIds("C2—C3")).toEqual(["C2", "C3"]);
    expect(parseCitationIds("C5-C6")).toEqual(["C5", "C6"]);
  });

  it("rejects non-citation brackets", () => {
    expect(parseCitationIds("A-I")).toEqual([]);
    expect(parseCitationIds("note")).toEqual([]);
    expect(parseCitationIds("C1–C40")).toEqual([]);
  });
});

describe("splitCitationText", () => {
  it("splits text from citation ranges", () => {
    expect(splitCitationText("Dose is listed [C1–C2].")).toEqual([
      { text: "Dose is listed " },
      { ids: ["C1", "C2"] },
      { text: "." },
    ]);
  });
});