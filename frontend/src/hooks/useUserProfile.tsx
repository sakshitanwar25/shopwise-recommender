import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";
import { shopwiseApi } from "../api/endpoints";

const STORAGE_KEY = "shopwise_active_demo_user_id";
const RECENTLY_VIEWED_KEY = "shopwise_recently_viewed_ids";

export interface UserProfileContextValue {
  userId: string | null;
  setUserId: (id: string) => void;
  clearUserId: () => void;
  recentlyViewedIds: string[];
  recordViewedProduct: (productId: string) => void;
}

const UserProfileContext = createContext<UserProfileContextValue | null>(null);

function readStoredUserId(): string | null {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw || !/^[1-9]\d*$/.test(raw)) return null;
    // Discard stale IEEE-754 rounded 19-digit IDs cached prior to string-ID fix
    if (raw.length >= 16 && raw.endsWith("000")) return null;
    return raw;
  } catch {
    return null;
  }
}

function readRecentlyViewed(): string[] {
  try {
    const raw = window.localStorage.getItem(RECENTLY_VIEWED_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .map((v) => (typeof v === "string" || typeof v === "number" ? String(v) : ""))
      .filter((v) => /^[1-9]\d*$/.test(v))
      .slice(0, 8);
  } catch {
    return [];
  }
}

export function UserProfileProvider({ children }: { children: ReactNode }) {
  const [userId, setUserIdState] = useState<string | null>(() => readStoredUserId());
  const [recentlyViewedIds, setRecentlyViewedIds] = useState<string[]>(() =>
    readRecentlyViewed(),
  );

  // Auto-select the first real anonymous sample user when none is chosen yet
  useEffect(() => {
    if (userId !== null) return;
    let cancelled = false;
    shopwiseApi
      .getSampleUsers(4)
      .then((res) => {
        if (!cancelled && res.users.length > 0) {
          const id = res.users[0].user_id;
          setUserIdState(id);
          try {
            window.localStorage.setItem(STORAGE_KEY, id);
          } catch {
            // ignore storage errors
          }
        }
      })
      .catch(() => {
        // handled cleanly by individual page error states
      });
    return () => {
      cancelled = true;
    };
  }, [userId]);

  const setUserId = useCallback((id: string) => {
    setUserIdState(id);
    try {
      window.localStorage.setItem(STORAGE_KEY, id);
    } catch {
      // ignore storage errors
    }
  }, []);

  const clearUserId = useCallback(() => {
    setUserIdState(null);
    try {
      window.localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore storage errors
    }
  }, []);

  const recordViewedProduct = useCallback((productId: string) => {
    setRecentlyViewedIds((prev) => {
      const next = [productId, ...prev.filter((id) => id !== productId)].slice(0, 8);
      try {
        window.localStorage.setItem(RECENTLY_VIEWED_KEY, JSON.stringify(next));
      } catch {
        // ignore storage errors
      }
      return next;
    });
  }, []);

  return (
    <UserProfileContext.Provider
      value={{ userId, setUserId, clearUserId, recentlyViewedIds, recordViewedProduct }}
    >
      {children}
    </UserProfileContext.Provider>
  );
}

// eslint-disable-next-line react-refresh/only-export-components
export function useUserProfile(): UserProfileContextValue {
  const ctx = useContext(UserProfileContext);
  if (!ctx) {
    throw new Error("useUserProfile must be used inside UserProfileProvider");
  }
  return ctx;
}
