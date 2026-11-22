import { describe, expect, it } from "vitest";
import { cn, formatBytes, truncate } from "./utils";

describe("utils", () => {
  it("merges class names", () => {
    expect(cn("px-2", "px-4")).toBe("px-4");
    expect(cn("text-sm", false && "hidden", "font-bold")).toBe("text-sm font-bold");
  });

  it("formats bytes", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(2048)).toBe("2.0 KB");
    expect(formatBytes(2 * 1024 * 1024)).toBe("2.0 MB");
    expect(formatBytes(null)).toBe("—");
  });

  it("truncates long strings", () => {
    expect(truncate("abcdefgh", 4)).toBe("abcd…");
    expect(truncate("abc", 4)).toBe("abc");
  });
});
