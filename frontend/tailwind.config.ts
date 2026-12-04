import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        ink: "#15233b",
        paper: "#f4f7fb",
        accent: "#326cf4",
      },
    },
  },
  plugins: [],
};

export default config;
