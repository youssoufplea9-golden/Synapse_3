/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: { 950: "#050d21", 900: "#091a3a", 800: "#0e2a5c", 700: "#143a80" },
        deep: { 600: "#1d4fb0", 500: "#2a63d4" },
        signal: { 300: "#7ae8fa", 400: "#2fd6f2", 500: "#12b9d8" },
        canvas: "#edf2f9",
        ink: "#0b1b33",
        line: "#d8e2f0",
        danger: "#d8455a",
      },
      fontFamily: {
        display: ['"Bricolage Grotesque Variable"', "system-ui", "sans-serif"],
        sans: ['"Public Sans Variable"', "system-ui", "sans-serif"],
      },
      keyframes: {
        scan: { "0%": { transform: "translateY(-10%)" }, "100%": { transform: "translateY(1000%)" } },
        rise: { "0%": { opacity: "0", transform: "translateY(6px)" }, "100%": { opacity: "1", transform: "none" } },
      },
      animation: { scan: "scan 1.8s ease-in-out infinite alternate", rise: "rise .35s ease-out both" },
    },
  },
  plugins: [],
};
