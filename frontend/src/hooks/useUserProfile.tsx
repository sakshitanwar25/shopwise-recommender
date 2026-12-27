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
  userId: number | null;
  setUserId: (id: number) => void;
  clearUserId: () => void;
  recentlyViewedIds: number[];
  recordViewedProduct: (productId: number) => void;
}

const UserProfileContext = createContext<UserProfileContextValue | null>(null);

function readStoredUserId(): number | null {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw || !/^\d+$/.test(raw)) return null;
    const num = Number(raw);
    return Number.isSafeInteger(num) && num > 0 ? num : null;
  } catch {
    return null;
  }
}

function readRecentlyViewed(): number[] {
  try {
    const raw = window.localStorage.getItem(RECENTLY_VIEWED_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((v): v is number => typeof v === "number" && Number.isSafeInteger(v) && v > 0)
      .slice(0, 8);
  } catch {
    return [];
  }
}

export function UserProfileProvider({ children }: { children: ReactNode }) {
  const [userId, setUserIdState] = useState<number | null>(() => readStoredUserId());
  const [recentlyViewedIds, setRecentlyViewedIds] = useState<number[]>(() =>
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
            window.localStorage.setItem(STORAGE_KEY, String(id));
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

  const setUserId = useCallback((id: number) => {
    setUserIdState(id);
    try {
      window.localStorage.setItem(STORAGE_KEY, String(id));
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

  const recordViewedProduct = useCallback((productId: number) => {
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
