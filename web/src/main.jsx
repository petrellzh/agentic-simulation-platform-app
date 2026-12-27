import { createRoot } from "react-dom/client";
import App from "./ui/App.jsx";
import { start } from "./store.js";
import "./lib/chart.css";
import "./styles.css";

start();
createRoot(document.getElementById("root")).render(<App />);
