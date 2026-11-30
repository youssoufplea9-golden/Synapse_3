import { Route, Routes } from "react-router-dom";
import Shell from "./components/Shell";
import About from "./pages/About";
import Analyze from "./pages/Analyze";
import Dashboard from "./pages/Dashboard";
import History from "./pages/History";
import Performance from "./pages/Performance";
import Results from "./pages/Results";

export default function App() {
  return (
    <Routes>
      <Route element={<Shell />}>
        <Route index element={<Dashboard />} />
        <Route path="analyze" element={<Analyze />} />
        <Route path="analyses/:id" element={<Results />} />
        <Route path="history" element={<History />} />
        <Route path="performance" element={<Performance />} />
        <Route path="about" element={<About />} />
        <Route path="*" element={<div className="panel p-8">This page does not exist.</div>} />
      </Route>
    </Routes>
  );
}
