import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        tennis: {
          bg: "#070b14",
          panel: "#0f172a",
          border: "#1e293b",
          lime: "#bef264",
        },
      },
    },
  },
  plugins: [],
};

export default config;
