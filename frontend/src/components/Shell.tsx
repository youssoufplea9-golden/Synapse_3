import { BarChart3, History, Info, LayoutDashboard, ScanSearch } from "lucide-react";
import { NavLink, Outlet } from "react-router-dom";

const NAV = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/analyze", label: "MRI analysis", icon: ScanSearch },
  { to: "/history", label: "History", icon: History },
  { to: "/performance", label: "Model performance", icon: BarChart3 },
  { to: "/about", label: "About", icon: Info },
];

export function BrandMark({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="8" fill="#12b9d8" fillOpacity="0.16" />
      <g stroke="#2fd6f2" strokeWidth="1.6" fill="none" strokeLinecap="round">
        <path d="M9 20l6-8 8 4M15 12l-1 11M23 16l-2 7" />
      </g>
      <g fill="#2fd6f2">
        <circle cx="9" cy="20" r="2.4" /><circle cx="15" cy="12" r="2.4" /><circle cx="23" cy="16" r="2.4" />
        <circle cx="14" cy="23" r="2.4" /><circle cx="21" cy="23" r="2.4" />
      </g>
    </svg>
  );
}

export default function Shell() {
  return (
    <div className="min-h-screen md:flex">
      <aside className="hidden md:flex md:w-60 md:flex-col md:sticky md:top-0 md:h-screen bg-navy-950 text-white px-4 py-6">
        <div className="flex items-center gap-2.5 px-2 mb-8">
          <BrandMark />
          <span className="font-display text-xl font-semibold tracking-tight">SYNAPSE 2.0</span>
        </div>
        <nav aria-label="Main" className="flex flex-col gap-1">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-md px-3 py-2 text-sm transition-colors ${
                  isActive ? "bg-navy-800 text-signal-300 font-semibold" : "text-slate-300 hover:bg-navy-900 hover:text-white"
                }`
              }
            >
              <Icon size={18} aria-hidden="true" />
              {label}
            </NavLink>
          ))}
        </nav>
        <p className="mt-auto px-2 text-xs leading-relaxed text-slate-400">
          Academic research prototype. Not clinically validated and not for diagnosis.
        </p>
      </aside>

      <header className="md:hidden flex items-center gap-2.5 bg-navy-950 text-white px-4 py-3">
        <BrandMark size={24} />
        <span className="font-display text-lg font-semibold">SYNAPSE 2.0</span>
      </header>

      <div className="flex-1 min-w-0">
        <main className="mx-auto max-w-6xl px-5 py-8 pb-28 md:pb-10">
          <Outlet />
        </main>
      </div>

      <nav aria-label="Main" className="md:hidden fixed bottom-0 inset-x-0 z-10 flex justify-around bg-navy-950 text-slate-300 border-t border-navy-800 py-1.5">
        {NAV.map(({ to, label, icon: Icon, end }) => (
          <NavLink key={to} to={to} end={end} aria-label={label}
            className={({ isActive }) => `flex flex-col items-center gap-0.5 px-2 py-1 text-[11px] ${isActive ? "text-signal-300" : ""}`}>
            <Icon size={20} aria-hidden="true" />
            {label.split(" ")[0]}
          </NavLink>
        ))}
      </nav>
    </div>
  );
}
