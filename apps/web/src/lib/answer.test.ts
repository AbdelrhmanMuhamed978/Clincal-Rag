import { describe, expect, it } from "vitest";
import { normalizeAnswer } from "./answer";

describe("normalizeAnswer", () => {
  it("returns null for non-object payloads", () => {
    expect(normalizeAnswer(null)).toBeNull();
    expect(normalizeAnswer("text")).toBeNull();
    expect(normalizeAnswer([])).toBeNull();
  });

  it("fills every array and string the UI renders", () => {
    const answer = normalizeAnswer({ bottomLine: "Use norepinephrine [C1]." });
    expect(answer).not.toBeNull();
    expect(answer?.bottomLine).toBe("Use norepinephrine [C1].");
    expect(answer?.patientApplication).toBe("");
    expect(answer?.rationale).toEqual([]);
    expect(answer?.uncertainty).toEqual([]);
    expect(answer?.missingData).toEqual([]);
    expect(answer?.nextSteps).toEqual([]);
    expect(answer?.citations).toEqual([]);
    expect(answer?.medications).toEqual([]);
    expect(answer?.empiricTherapy).toEqual([]);
    expect(answer?.abbreviations).toEqual([]);
    expect(answer?.source).toBe("deterministic");
  });

  it("drops malformed medication, empiric and abbreviation entries", () => {
    const answer = normalizeAnswer({
      medications: [{ dose: "1 g" }, { drug: "ceftriaxone", dose: "1 g", citations: ["C2"] }],
      empiricTherapy: [{ text: "Vancomycin" }, "not-an-object", { text: "" }],
      abbreviations: [{ abbr: "AKI" }, { expansion: "acute kidney injury" }, null],
    });
    expect(answer?.medications).toEqual([
      {
        drug: "ceftriaxone",
        dose: "1 g",
        route: null,
        frequency: null,
        duration: null,
        population: null,
        monitoring: null,
        citations: ["C2"],
      },
    ]);
    expect(answer?.empiricTherapy?.[0].label).toBe("guideline");
    expect(answer?.empiricTherapy).toHaveLength(1);
    expect(answer?.abbreviations).toEqual([]);
  });

  it("coerces legacy string rationale and non-string scalars", () => {
    const answer = normalizeAnswer({
      bottomLine: 42,
      rationale: ["first reason", { text: "second reason", citations: ["C1", 7] }],
      citations: ["C1", 2],
      empiricTherapy: [{ text: "consider piperacillin", label: null }],
    });
    expect(answer?.bottomLine).toBe("42");
    expect(answer?.rationale).toEqual([
      { text: "first reason", citations: [] },
      { text: "second reason", citations: ["C1", "7"] },
    ]);
    expect(answer?.citations).toEqual(["C1", "2"]);
    expect(answer?.empiricTherapy?.[0].label).toBe("guideline");
  });
});
