import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { apiClient } from '@/lib/api/client';
import type {
  VocabularyEntry,
  VocabularyEntryCreate,
  VocabularyEntryUpdate,
} from '@/lib/api/types';

const VOCABULARY_KEY = ['settings', 'vocabulary'] as const;

/** Manage user-defined replacements applied to refined transcripts. */
export function useVocabulary() {
  const queryClient = useQueryClient();

  const query = useQuery({
    queryKey: VOCABULARY_KEY,
    queryFn: () => apiClient.listVocabulary(),
    // No refetchInterval: this data only ever changes from this page.
  });

  const createMutation = useMutation({
    mutationFn: (data: VocabularyEntryCreate) =>
      apiClient.createVocabularyEntry(data),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: VOCABULARY_KEY });
    },
  });

  const updateMutation = useMutation({
    mutationFn: ({
      id,
      patch,
    }: {
      id: string;
      patch: VocabularyEntryUpdate;
    }) => apiClient.updateVocabularyEntry(id, patch),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: VOCABULARY_KEY });
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => apiClient.deleteVocabularyEntry(id),
    // Optimistic removal — deleting a row should feel instant, and the
    // rollback below restores it if the server disagrees.
    onMutate: async (id) => {
      await queryClient.cancelQueries({ queryKey: VOCABULARY_KEY });
      const prev = queryClient.getQueryData<VocabularyEntry[]>(VOCABULARY_KEY);
      if (prev) {
        queryClient.setQueryData<VocabularyEntry[]>(
          VOCABULARY_KEY,
          prev.filter((e) => e.id !== id),
        );
      }
      return { prev };
    },
    onError: (_err, _id, ctx) => {
      if (ctx?.prev) queryClient.setQueryData(VOCABULARY_KEY, ctx.prev);
    },
    onSettled: () => {
      queryClient.invalidateQueries({ queryKey: VOCABULARY_KEY });
    },
  });

  return {
    entries: query.data ?? [],
    isLoading: query.isLoading,
    create: createMutation.mutate,
    createAsync: createMutation.mutateAsync,
    update: updateMutation.mutate,
    remove: deleteMutation.mutate,
  };
}
