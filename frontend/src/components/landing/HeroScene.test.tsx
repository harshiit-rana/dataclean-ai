import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import HeroScene from "./HeroScene";

describe("HeroScene (#152)", () => {
  it("shows the fallback where WebGL is missing, as in jsdom, instead of failing", () => {
    render(<HeroScene fallback={<p>flat picture</p>} />);
    expect(screen.getByText("flat picture")).toBeInTheDocument();
  });
});
