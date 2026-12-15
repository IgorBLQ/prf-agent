import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { approved } from "./fixtures";

// TypeScript checks the fixtures against lib/types.ts, and these tests check them against the
// schema the backend publishes, so a field renamed on one side only fails here.
const snapshot = resolve(process.cwd(), "../backend/tests/snapshots/openapi.json");
const { schemas } = JSON.parse(readFileSync(snapshot, "utf-8")).components;

function fields(schema: string): string[] {
  return Object.keys(schemas[schema].properties).sort();
}

describe("the types match the API schema", () => {
  it("ChatResponse", () => {
    expect(Object.keys(approved).sort()).toEqual(fields("ChatResponse"));
  });

  it("Review", () => {
    expect(Object.keys(approved.review ?? {}).sort()).toEqual(fields("ReviewOut"));
  });

  it("Step", () => {
    expect(Object.keys(approved.trace[0]).sort()).toEqual(fields("StepOut"));
  });
});
