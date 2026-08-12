import { Plus, Trash2 } from 'lucide-react';
import { type FormEvent, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table';
import { Toggle } from '@/components/ui/toggle';
import { useToast } from '@/components/ui/use-toast';
import { useVocabulary } from '@/lib/hooks/useVocabulary';
import type { VocabularyLanguage } from '@/lib/api/types';
import { SettingSection } from './SettingRow';

/** Entries offered on the empty state — one click each, no typing. */
const SUGGESTIONS: Array<{ spoken: string; written: string }> = [
  { spoken: 'github', written: 'GitHub' },
  { spoken: 'voicebox', written: 'Voicebox' },
  { spoken: 'tauri', written: 'Tauri' },
];

export function VocabularyPage() {
  const { t } = useTranslation();
  const { toast } = useToast();
  const { entries, isLoading, createAsync, update, remove } = useVocabulary();

  const [spoken, setSpoken] = useState('');
  const [written, setWritten] = useState('');
  const [language, setLanguage] = useState<VocabularyLanguage>('all');

  const languageLabel = (value: VocabularyLanguage) =>
    t(`settings.vocabulary.language.${value}`);

  const add = async (
    entry: { spoken: string; written: string; language?: VocabularyLanguage },
  ) => {
    try {
      await createAsync({
        spoken: entry.spoken.trim(),
        written: entry.written.trim(),
        language: entry.language ?? 'all',
      });
      setSpoken('');
      setWritten('');
    } catch (error) {
      toast({
        title: t('settings.vocabulary.add.failed'),
        description: error instanceof Error ? error.message : String(error),
        variant: 'destructive',
      });
    }
  };

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (!spoken.trim() || !written.trim()) return;
    void add({ spoken, written, language });
  };

  return (
    <div className="space-y-8">
      <SettingSection
        title={t('settings.vocabulary.title')}
        description={t('settings.vocabulary.description')}
      >
        <form onSubmit={onSubmit} className="flex flex-wrap items-end gap-3 py-4">
          <div className="flex-1 min-w-[180px] space-y-1.5">
            <label htmlFor="vocabSpoken" className="text-sm font-medium">
              {t('settings.vocabulary.add.spokenLabel')}
            </label>
            <Input
              id="vocabSpoken"
              value={spoken}
              onChange={(e) => setSpoken(e.target.value)}
              placeholder={t('settings.vocabulary.add.spokenPlaceholder')}
            />
          </div>

          <div className="flex-1 min-w-[180px] space-y-1.5">
            <label htmlFor="vocabWritten" className="text-sm font-medium">
              {t('settings.vocabulary.add.writtenLabel')}
            </label>
            <Input
              id="vocabWritten"
              value={written}
              onChange={(e) => setWritten(e.target.value)}
              placeholder={t('settings.vocabulary.add.writtenPlaceholder')}
            />
          </div>

          <div className="w-[160px] space-y-1.5">
            <span className="text-sm font-medium">
              {t('settings.vocabulary.add.languageLabel')}
            </span>
            <Select
              value={language}
              onValueChange={(v) => setLanguage(v as VocabularyLanguage)}
            >
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">{languageLabel('all')}</SelectItem>
                <SelectItem value="en">{languageLabel('en')}</SelectItem>
                <SelectItem value="fr">{languageLabel('fr')}</SelectItem>
              </SelectContent>
            </Select>
          </div>

          <Button type="submit" disabled={!spoken.trim() || !written.trim()}>
            <Plus className="h-4 w-4 mr-1.5" />
            {t('settings.vocabulary.add.submit')}
          </Button>
        </form>
      </SettingSection>

      {isLoading ? (
        <p className="text-sm text-muted-foreground">
          {t('settings.vocabulary.table.loading')}
        </p>
      ) : entries.length === 0 ? (
        <div className="rounded-xl border border-dashed border-border p-8 text-center space-y-4">
          <p className="text-sm text-muted-foreground">
            {t('settings.vocabulary.empty.title')}
          </p>
          <div className="flex flex-wrap justify-center gap-2">
            {SUGGESTIONS.map((s) => (
              <Button
                key={s.spoken}
                variant="outline"
                size="sm"
                onClick={() => void add(s)}
              >
                <Plus className="h-3.5 w-3.5 mr-1.5" />
                {s.spoken} → {s.written}
              </Button>
            ))}
          </div>
        </div>
      ) : (
        <div className="rounded-xl border border-border overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>{t('settings.vocabulary.table.spoken')}</TableHead>
                <TableHead>{t('settings.vocabulary.table.written')}</TableHead>
                <TableHead className="w-[150px]">
                  {t('settings.vocabulary.table.language')}
                </TableHead>
                <TableHead className="w-[110px]">
                  {t('settings.vocabulary.table.enabled')}
                </TableHead>
                <TableHead className="w-[60px]" />
              </TableRow>
            </TableHeader>
            <TableBody>
              {entries.map((entry) => (
                <TableRow key={entry.id}>
                  <TableCell>
                    <Input
                      defaultValue={entry.spoken}
                      // Commit on blur rather than per-keystroke: one PUT per
                      // edit instead of one per character.
                      onBlur={(e) => {
                        const value = e.target.value.trim();
                        if (value && value !== entry.spoken) {
                          update({ id: entry.id, patch: { spoken: value } });
                        }
                      }}
                    />
                  </TableCell>
                  <TableCell>
                    <Input
                      defaultValue={entry.written}
                      onBlur={(e) => {
                        const value = e.target.value.trim();
                        if (value && value !== entry.written) {
                          update({ id: entry.id, patch: { written: value } });
                        }
                      }}
                    />
                  </TableCell>
                  <TableCell>
                    <Select
                      value={entry.language}
                      onValueChange={(v) =>
                        update({
                          id: entry.id,
                          patch: { language: v as VocabularyLanguage },
                        })
                      }
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="all">{languageLabel('all')}</SelectItem>
                        <SelectItem value="en">{languageLabel('en')}</SelectItem>
                        <SelectItem value="fr">{languageLabel('fr')}</SelectItem>
                      </SelectContent>
                    </Select>
                  </TableCell>
                  <TableCell>
                    <Toggle
                      checked={entry.enabled}
                      onCheckedChange={(v) =>
                        update({ id: entry.id, patch: { enabled: v } })
                      }
                    />
                  </TableCell>
                  <TableCell>
                    <Button
                      variant="ghost"
                      size="icon"
                      aria-label={t('settings.vocabulary.table.remove')}
                      onClick={() => remove(entry.id)}
                    >
                      <Trash2 className="h-4 w-4 text-muted-foreground" />
                    </Button>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}
    </div>
  );
}
