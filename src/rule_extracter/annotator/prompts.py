# src/rule_extracter/annotator/prompts.py
import base64
import json
import mimetypes
from pathlib import Path
from typing import Any, Dict, List, Tuple, Type

from pydantic import BaseModel

from .schemas import (
    CanonicalSection,
    EvidenceSegment,
    SectionChunk,
    VisualContextBundle,
    VisualEvidenceBatch,
    VisualPlaceholder,
    model_dump_jsonable,
    pydantic_json_schema,
)

ANNOTATION_SCHEMA_TARGET = r'''
{
  "annotations": [
    {
      "evidence_text": "...",
      "source_modality": "image|image+text_context",
      "evidence_unit_ids": ["visual-unit-id"],
      "summary": "klinische Kontextzusammenfassung auf Deutsch",
      "context": {
        "subjects": [],
        "procedure": [],
        "patient_population": [],
        "conditions": [],
        "diagnostic_criteria": [],
        "thresholds": [],
        "exclusions": []
      },
      "recommendation": {
        "type": "medication|procedure|diagnostic|monitoring|referral|documentation|triage|classification|contraindication|supportive_care|no_action|other",
        "strength": "must|should|may|must_not|conditional|unspecified",
        "certainty": "definite|conditional|speculative"
      },
      "actions": {
        "drugs": [],
        "doses": [],
        "routes": [],
        "durations": [],
        "frequencies": [],
        "procedures": [],
        "monitoring": [],
        "instruments": [],
        "preparation_steps": [],
        "other_actions": []
      },
      "timing": [],
      "logic": {
        "if": {"operator": "all_of", "value": "", "operands": []},
        "unless": {"operator": "any_of", "value": "", "operands": []}
      }
    }
  ],
  "coverage": {
    "reviewed_segment_ids": [],
    "covered_segment_ids": [],
    "context_only_segment_ids": [],
    "unresolved_segment_ids": [],
    "coverage_complete": false
  }
}
'''.strip()


SINGLE_ANNOTATION_SCHEMA_TARGET = r'''
{
  "summary": "klinische Kontextzusammenfassung auf Deutsch",
  "context": {
    "subjects": [],
    "procedure": [],
    "patient_population": [],
    "conditions": [],
    "diagnostic_criteria": [],
    "thresholds": [],
    "exclusions": []
  },
  "recommendation": {
    "type": "medication|procedure|diagnostic|monitoring|referral|documentation|triage|classification|contraindication|supportive_care|no_action|other",
    "strength": "must|should|may|must_not|conditional|unspecified",
    "certainty": "definite|conditional|speculative"
  },
  "actions": {
    "drugs": [],
    "doses": [],
    "routes": [],
    "durations": [],
    "frequencies": [],
    "procedures": [],
    "monitoring": [],
    "instruments": [],
    "preparation_steps": [],
    "other_actions": []
  },
  "timing": [],
  "logic": {
    "if": {"operator": "all_of", "value": "", "operands": []},
    "unless": {"operator": "any_of", "value": "", "operands": []}
  }
}
'''.strip()


TEXT_ANNOTATION_BATCH_SCHEMA_TARGET = r'''
{
  "annotations": [
    {
      "evidence_text": "exakte direkte Teilphrase für diese einzelne Aussage",
      "summary": "klinische Kontextzusammenfassung auf Deutsch",
      "context": {
        "subjects": [],
        "procedure": [],
        "patient_population": [],
        "conditions": [],
        "diagnostic_criteria": [],
        "thresholds": [],
        "exclusions": []
      },
      "recommendation": {
        "type": "medication|procedure|diagnostic|monitoring|referral|documentation|triage|classification|contraindication|supportive_care|no_action|other",
        "strength": "must|should|may|must_not|conditional|unspecified",
        "certainty": "definite|conditional|speculative"
      },
      "actions": {
        "drugs": [],
        "doses": [],
        "routes": [],
        "durations": [],
        "frequencies": [],
        "procedures": [],
        "monitoring": [],
        "instruments": [],
        "preparation_steps": [],
        "other_actions": []
      },
      "timing": [],
      "logic": {
        "if": {"operator": "all_of", "value": "", "operands": []},
        "unless": {"operator": "any_of", "value": "", "operands": []}
      }
    }
  ],
  "coverage": {
    "reviewed_segment_ids": [],
    "covered_segment_ids": [],
    "context_only_segment_ids": [],
    "unresolved_segment_ids": [],
    "coverage_complete": false
  }
}
'''.strip()


LANGUAGE_AND_EVIDENCE_RULES = r'''
SPRACHE UND QUELLENTREUE

- JSON-Schlüssel und Enum-Werte bleiben exakt in der englischen Schemaform.
- Alle extrahierten Freitextwerte bleiben in der Originalsprache der Quelle.
- Ausnahme: summary wird immer als natürlich formulierte klinische Erklärung
  auf Deutsch verfasst; summary ist keine Evidenzphrase und darf den belegten
  Inhalt paraphrasieren, aber weder ergänzen noch verstärken.
- Deutschen Quelltext niemals ins Englische übersetzen.
- Quelltext nicht stilistisch glätten, medizinisch ergänzen oder durch Synonyme ersetzen.
- Klinisch relevante Abkürzungen, Zahlen, Einheiten, Vergleichszeichen und Negationen bewahren.
- Ausschließlich explizite Evidenz aus den jeweils erlaubten Quellen verwenden:
  SELF-CONTAINED RULE EVIDENCE, gemäß EVIDENZPRIORITÄT zulässiger
  SUPPORTING CONTEXT oder das sichtbare Visual.
- Kein externes medizinisches Wissen und keine plausiblen, aber unbelegten Ergänzungen.
- Für fehlende Listenwerte leere Arrays [] verwenden. Für fehlende Logik die
  unten definierten leeren all_of-/any_of-Ausdrücke verwenden.
- Niemals Platzhalter wie "keine", "none", "N/A" oder "nicht vorhanden" als Arraywert ausgeben.
'''.strip()


GERMAN_RECOMMENDATION_RULES = r'''
DEUTSCHE EMPFEHLUNGSSPRACHE

recommendation.strength anhand des tatsächlichen Wortlauts bestimmen:

- "muss", "obligat", "ist ... durchzuführen", "ist ... zu vermerken",
  "ist erforderlich", "hat zu erfolgen" sowie eindeutige Imperative
  wie "einstellen", "sicherstellen", "beginnen", "anschließen" -> must
- "soll", "sollte" -> should
- "kann", "darf", "ggf.", "eventuell", "evtl.", "kann erwogen werden" -> may
- "soll erwogen werden" -> should; die Handlung bleibt "... erwägen"
- "darf nicht", "soll nicht", "nicht verabreichen", "ist kontraindiziert" -> must_not
- "in der Regel nicht erforderlich", "in der Regel nicht notwendig",
  "keine zusätzliche ... notwendig" -> type no_action; strength meist should
  oder unspecified, niemals automatisch must_not
- Eine unmodalisierte klinische Handlungsphrase ist nur dann eine SOP-Anweisung,
  wenn sie erkennbar in einer Behandlungs-, Verfahrens-, Checklisten- oder
  Empfehlungstruktur steht. Beispiele: "SpO2, 5-K-EKG, NIBD", "Seitenlage"
  oder "Regelmäßige Blutgasanalyse". Dann type passend zur Handlung und
  strength should verwenden.
- Eine reine Tatsachenbeschreibung, Definition, Risikobeschreibung,
  Ätiologiezeile, Eigenschaft, Taxonomie oder Medikamenteneigenschaft ohne
  Handlungsaufforderung ist eine beschreibende Aussage: type classification,
  strength unspecified. Nicht allein wegen des medizinischen Gegenstands
  medication, procedure oder diagnostic wählen.
- classification ist im bestehenden Schema das Label für eine beschreibende
  klinische Aussage ohne angeordnete Handlung; es behauptet nicht, dass der
  Inhalt zwingend eine formale Taxonomie ist.
- Sobald der Text eine Maßnahme anordnet, ist die Aussage keine classification.
- Beatmungsmanöver, Lagerung, Interventionen und auszuführende klinische
  Maßnahmen -> procedure.
- Medikamentengabe, Fortführung, Anpassung oder Vermeidung -> medication.
- Auszuführender diagnostischer Test zur Abklärung -> diagnostic.
- Wiederholte Beobachtung, Kontrolle oder Messung -> monitoring.
- Explizit nicht erforderliche Maßnahme -> no_action.
- Explizites Verbot oder eine Kontraindikation -> contraindication.
- other nur verwenden, wenn keine spezifischere Klasse passt.
- recommendation.type nach der tatsächlich behaupteten Aussage bestimmen,
  nicht nach dem Fachgebiet, Medikamentennamen oder Verfahrenswort allein.
- conditional nur verwenden, wenn eine bedingte Regel vorliegt und kein
  eindeutigeres Modalverb vorhanden ist. Bedingungen zusätzlich in logic.if.

recommendation.certainty beschreibt ausschließlich die Evidenzklarheit:

- vollständig, unmittelbar und ohne ungelöste Konsistenzfrage belegt -> definite
- vollständig belegt, aber nur unter einer expliziten Bedingung/Verzweigung
  oder durch einen eindeutig zugehörigen lokalen Strukturbezug gültig -> conditional
- nach Prüfung oder Reparatur weiterhin unvollständig, mehrdeutig,
  widersprüchlich oder nicht sicher auflösbar -> speculative
- speculative niemals verwenden, um unbelegte Werte zu erfinden; belegte
  Teilinformationen bleiben erhalten und unsichere Felder bleiben leer.
'''.strip()


CONTEXTUAL_SUMMARY_RULES = r'''
KONTEXTUELLE KLINISCHE ZUSAMMENFASSUNG

- Erzeuge summary gemeinsam mit genau der Annotation, zu der sie gehört.
- Schreibe vollständig auf Deutsch, professionell und klinisch präzise.
- Formuliere 1 bis 3 zusammenhängende Sätze mit ungefähr 25 bis 80 Wörtern.
- Erkläre die Bedeutung der strukturierten Annotation in ihrem unmittelbaren
  SOP-Kontext: in welcher Situation die Aussage gilt und was festgestellt,
  klassifiziert, empfohlen, verlangt, vermieden oder dokumentiert wird.
- Verknüpfe nur soweit belegt Patientengruppe/Zustand, Auslöser, Handlung oder
  Klassifikation, Medikament, Dosis, Route, Timing, Schwelle, Ausnahme und Ziel.
- Bei classification die fachliche Beziehung verständlich machen, etwa welches
  Merkmal, Symptom oder Kriterium welchem Gegenstand oder Zustand zugeordnet ist.
- logic.if und logic.unless in eindeutiger natürlicher Bedingungssprache wiedergeben.
- SECTION HEADING, Struktursegmente und zulässiger SUPPORTING CONTEXT dürfen
  Pronomen, Tabellenzeilen, Listenhierarchie und Versorgungsschritt auflösen.
  Niemals eine unabhängige Nachbarregel importieren.
- Die strukturierten Felder derselben Annotation sind verbindlich. summary darf
  ihnen nicht widersprechen und recommendation.strength weder verstärken noch
  abschwächen.
- Kein externes Wissen, keine erfundenen Ursachen, Ziele oder zeitlichen Abläufe.
- Keine Formulierungen wie „die Annotation“, „der Quelltext“, „im PDF“,
  „bitte prüfen“ oder „laut Dokument“.
- Keine Überschrift, Aufzählung, Tag-Liste oder bloße Kopie von evidence_text.
'''.strip()


ACTION_COMPLETENESS_RULES = r'''
AKTIONSVOLLSTÄNDIGKEIT

- context.subjects enthält die ausdrücklich benannte Entität, über die eine
  beschreibende Aussage gemacht wird. Bei einer Tabelle sind dies die für die
  Zeile geltenden Zeilenüberschriften bzw. der hierarchische row_path.
- Ein Wert in context.subjects ist keine Handlung. Ein dort genannter Wirkstoff
  gehört nur bei einer tatsächlichen Gabe/Fortführung/Anpassung zusätzlich in
  actions.drugs.
- context.procedure beschreibt den klinischen Kontext oder Eingriff.
- actions.procedures beschreibt eine ausdrücklich auszuführende Handlung.
- Ein Medikament gehört nur dann in actions.drugs, wenn es verabreicht,
  fortgeführt, angepasst, reduziert, beendet, vermieden oder erwogen wird.
  Eine Erwähnung als Ursache, Risikofaktor, Vortherapie oder Beispiel ist keine Aktion.
- Wenn vollständiger Medikamentenname und Abkürzung gemeinsam belegt sind,
  den vollständigen Namen erhalten; nicht nur die Abkürzung ausgeben.
- Generische Begriffe wie "normale Tagesdosis", "Dosis", "Therapie" oder
  "Medikation" sind keine Medikamentennamen und gehören nicht in actions.drugs.
- Arzneimittel/Wirkstoffklasse -> actions.drugs
- Dosis oder Konzentration -> actions.doses
- Applikationsweg -> actions.routes
- Behandlungsdauer -> actions.durations
- Frequenz/Wiederholungsintervall -> actions.frequencies
- Eingriff, Test oder konkrete klinische Maßnahme -> actions.procedures
- Überwachung, Vitalparameter, Labor oder Verlaufskontrolle -> actions.monitoring
- Gerät, Instrument, Katheter oder Tubus -> actions.instruments
- Vorbereitung vor Eingriff/Anästhesie -> actions.preparation_steps
- Sonstige explizite Handlung wie "fortführen", "erwägen",
  "Rücksprache halten" oder "dokumentieren" -> actions.other_actions
- Enthält eine handlungsbezogene SELF-CONTAINED RULE EVIDENCE explizit eine
  Dosis, Route, Dauer oder Frequenz, darf das entsprechende actions-Array nicht
  leer bleiben.
- In einer rein beschreibenden Eigenschafts-/Äquivalenztabelle keine
  actions-Felder befüllen, nur um Zahlen zu erhalten. Die belegte Eigenschaft
  passend als classification mit dem Zeilengegenstand in context.subjects und
  den Eigenschaften in context.thresholds/diagnostic_criteria erhalten; daraus
  keine Gabe oder Frequenz erfinden.
- Bei recommendation.type = medication und einer expliziten Medikamentenhandlung
  muss actions.drugs befüllt sein.
- Bei recommendation.type = monitoring muss actions.monitoring befüllt sein.
'''.strip()


TIMING_AND_LOGIC_RULES = r'''
TIMING UND LOGIK

timing:
- Explizite Startzeitpunkte, Deadlines, relative Zeitpunkte, Review-Zeitpunkte
  oder Zeitfenster extrahieren.
- Beispiele: "vor Anästhesieeinleitung", "nach Intubation",
  "erneut nach Seitlagerung", "etwa 30 Min. vor OP-Ende",
  "15 Minuten nach Beginn der ELV", "bis zur sicheren Nahrungsaufnahme".
- Zeitangaben wie "präoperativ", "perioperativ", "intraoperativ" und
  "postoperativ" gehören in timing, niemals allein in context.procedure.
- Eine reine Behandlungsdauer gehört in actions.durations.
- "regelmäßig" oder "alle 15 Minuten" gehört in actions.frequencies und kann
  zusätzlich in timing stehen, wenn es den Ablauf steuert.

logic.if und logic.unless sind rekursive Boolesche Ausdrücke:
- Ein Blatt hat exakt die Form
  {"operator":"condition","value":"exakter Bedingungswortlaut","operands":[]}.
- Wenn ALLE Bedingungen gelten müssen: operator=all_of mit den Bedingungen
  in operands.
- Wenn MINDESTENS EINE Alternative genügt: operator=any_of. Explizites
  "oder"/"bzw."/"entweder ... oder" niemals als all_of darstellen.
- Eine explizit verneinte Bedingung oder ein verfolgter Nein-Zweig erhält
  operator=not mit genau einem condition- oder Gruppenausdruck als Operand.
- AND und OR dürfen beliebig verschachtelt werden. Die Operatorstruktur darf
  nicht durch eine flache Liste ersetzt werden.
- Nur operator=condition trägt value. all_of/any_of/not haben value="".
- Keine Bedingung: logic.if =
  {"operator":"all_of","value":"","operands":[]}.
- Keine Ausnahme: logic.unless =
  {"operator":"any_of","value":"","operands":[]}.

logic.if:
- Nur echte ausführungssteuernde Trigger, Patientenkriterien, Schwellen,
  Kategorien, Scores, Zonen, Tabellenbedingungen oder Verzweigungen.
- Eine Erkrankung oder ein Patientenzustand gehört nur dann in logic.if,
  wenn der Wortlaut ausdrücklich zeigt, dass davon die Handlung abhängt.
- Dieselbe Formulierung nicht gleichzeitig in context.conditions und
  logic.if ausgeben.
- "ggf.", "eventuell" oder "evtl." allein sind keine Trigger.
- Ein im Text vorhandener Schwellenwert, der die Handlung auslöst,
  muss in logic.if stehen.

logic.unless:
- Nur echte Ausnahmen, Ausschlüsse, Kontraindikationen, Stoppkriterien
  oder Override-Bedingungen.
- Mehrere voneinander unabhängige Ausnahmen sind normalerweise any_of:
  sobald eine davon gilt, greift die Ausnahme.
- Präferenzen wie "wenn möglich per os" oder "möglichst kontralateral"
  sind keine unless-Bedingungen.

Beispiele:
- "bei Fieber, Infekt oder Operation" -> any_of(Fieber, Infekt, Operation).
- "NNRI und große Operation" -> all_of(NNRI, große Operation).
- "NNRI und (Fieber oder Infekt)" -> all_of(NNRI, any_of(Fieber, Infekt)).
- Flowchart "Adrenalektomie geplant? -> Nein" -> not(condition(
  "Adrenalektomie geplant?")); der übrige Pfad wird mit all_of verknüpft.
'''.strip()


TARGET_SPAN_PRIORITY_RULES = r'''
EVIDENZPRIORITÄT FÜR TEXTSPANNEN

- RELATIONSHIP-LABELLED EVIDENCE SEGMENTS machen die Herkunft nachvollziehbar:
  role=shared_rule/direct trägt dieselbe klinische Regel; role=inherited gilt
  nur über den angegebenen Strukturbezug; role=retrieval_context dient nur
  dem Verständnis und belegt für sich keine neue Handlung.
- SELF-CONTAINED RULE EVIDENCE ist die primäre Quelle und enthält die
  vollständige klinische Logikeinheit.
- Explizite Angaben daraus dürfen nicht durch SECTION HEADING oder
  SUPPORTING CONTEXT ersetzt, verallgemeinert oder gelöscht werden.
- SUPPORTING CONTEXT darf ergänzend verwendet werden, um:
  1. den unmittelbar geltenden Eingriff oder Versorgungskontext zu bestimmen;
  2. eine Überschrift oder Listen-Einleitung zu übernehmen;
  3. einen eindeutigen Rückverweis oder ein Pronomen aufzulösen;
  4. die vollständige Medikamentenbezeichnung zu übernehmen, wenn im
     SELF-CONTAINED RULE EVIDENCE nur die zugehörige Abkürzung steht;
  5. geerbtes Timing, Route oder einen Trigger aus derselben Listenstruktur
     zu übernehmen;
  6. einen unmittelbar verbundenen Satz zu berücksichtigen, der zum
     Verständnis derselben Empfehlung notwendig ist.
- Aus SUPPORTING CONTEXT übernommene Werte müssen dort ausdrücklich stehen.
- Inhaltlich und strukturell zusammengehörige Tabellenbestandteile dürfen
  gemeinsam verwendet werden: Tabellenüberschrift, Zeilenbezeichnung,
  zutreffende Spaltenüberschrift, Zellwert, Einheit, Fußnote und unmittelbar
  erklärender Begleittext bilden zusammen eine Evidenzbeziehung.
- Ebenso dürfen eine gemeinsame Listen-Einleitung und ihre abhängigen
  Unterpunkte oder direkt verbundene Sätze gemeinsam ausgewertet werden.
- Enthält dieser gemeinsame Kontext mehrere eigenständige Aussagen, dafür
  mehrere Annotationen erzeugen. Gemeinsamen Kontext nicht abschneiden und
  dieselbe Aussage nicht doppelt ausgeben.
- Nur inhaltlich unabhängige benachbarte Empfehlungen, Tabellenzeilen oder
  Absätze dürfen nicht miteinander vermischt werden.
- SUPPORTING CONTEXT darf keine neue Handlung, Bedingung oder Medikation
  erzeugen, die nicht zur Regelevidenz gehört.
- Räumliche Nähe oder derselbe Seiten-Snapshot allein ist kein Strukturbezug.
- Eine Handlung darf aus mehreren Segmenten zusammengesetzt werden, wenn deren
  relationship dieselbe Tabellenzeile, Header-Zell-Beziehung, Listen-Einleitung,
  Algorithmusroute oder direkt verbundenen Satz ausdrücklich kennzeichnet.
- SECTION HEADING darf explizite Diagnosen, Bedingungen, Medikamente,
  Verfahren oder Handlungen aus der Regelevidenz niemals überschreiben.
'''.strip()


VISUAL_EXCLUSION_RULES = r'''
NICHT ANNOTIEREN

- Logos, Siegel, Wasserzeichen und Dekoration;
- Seitenkopf, Seitenfuß, Seitenzahl, Rahmen und Trennlinien;
- Signaturen, Freigabeblöcke, Verantwortlichenlisten und Stempel;
- Versionshistorien, Revisions- und Metadatentabellen;
- Literatur, Zitate, Autorenangaben, Affiliations und Copyright;
- Abkürzungsverzeichnisse allein, außer sie erklären eine unmittelbar
  benachbarte klinische Regel;
- generische Illustrationen ohne konkrete Regel, Schwelle, Klassifikation,
  Dosis oder Handlung;
- klinisch klingende Wörter ohne klinisch relevante Beziehung.
'''.strip()


SNAPSHOT_RULES = r'''
PAGE-SNAPSHOTS SIND NUR LESEHILFEN

- Der Full-Page-Snapshot dient AUSSCHLIESSLICH der Orientierung (Struktur, Legenden, Layout).
- Er darf NIEMALS als primäre Quelle für klinische Regeln, Evidenz oder Annotationen herangezogen werden.
- Alle extrahierten Inhalte (Daten, Schwellen, Handlungen) MÜSSEN direkt aus dem primär zugeschnittenen Visual (TARGET) stammen.
'''.strip()


def encode_image_data_url(image_path: Path) -> str:
    mime_type = mimetypes.guess_type(str(image_path))[0] or "image/png"
    data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{data}"


def schema_instruction(model: Type[BaseModel]) -> str:
    schema = json.dumps(pydantic_json_schema(model), ensure_ascii=False)
    return (
        "Gib ausschließlich ein gültiges JSON-Objekt zurück, das exakt diesem "
        f"JSON-Schema entspricht:\n{schema}"
    )


def build_visual_conversion_messages(
    bundle: VisualContextBundle,
    raw_visual_response: str,
) -> List[Dict[str, str]]:
    placeholder = bundle.placeholder
    system_prompt = f'''
Du bist ein spezialisierter medizinischer JSON-Konverter. Wandle rohe
multimodale Extraktionsnotizen in strikte, evidenzgebundene klinische
Annotationen um.

{LANGUAGE_AND_EVIDENCE_RULES}

{GERMAN_RECOMMENDATION_RULES}

{CONTEXTUAL_SUMMARY_RULES}

{ACTION_COMPLETENESS_RULES}

{TIMING_AND_LOGIC_RULES}

{VISUAL_EXCLUSION_RULES}

{SNAPSHOT_RULES}

KONVERTIERUNGSREGELN

1. Alle expliziten klinischen Beziehungen erhalten, insbesondere Population,
   Bedingung, Schwelle, Dosis, Route, Frequenz, Dauer, Timing, Ausnahme und Endpunkt.
2. Trigger, Patientenkriterien, Tabellenzeilen, Kategorien und Verzweigungen
   nur dann logic.if zuordnen, wenn sie die Ausführung der Handlung steuern;
   allgemeine Patientenzustände gehören in context.conditions.
3. Echte Ausnahmen, Kontraindikationen, Stopp- und Override-Bedingungen
   logic.unless zuordnen.
4. Unabhängige klinische Regeln trennen.
5. Beschreibende Taxonomien/Eigenschaften als classification + unspecified.
6. Bereits paraphrasierte Rohnotizen nicht in vermeintlichen Originalwortlaut
   zurückübersetzen.
7. Administrative, bibliografische und dekorative Inhalte verwerfen.
8. Keine doppelten Annotationen.
9. Jede Annotation muss primär durch das zugeschnittene Visual belegt sein.
   Zugehöriger Textkontext darf Beziehungen klären, aber niemals als
   eigenständige source_modality=text_context-Annotation ausgegeben werden.
10. Falls strukturierte Evidenzeinheiten vorliegen, jede Annotation mit
    evidence_unit_ids auf genau ihre tragenden Einheiten zurückführen.

KONSISTENZPRÜFUNG

- medication + explizite Medikamentenhandlung -> actions.drugs nicht leer.
- monitoring -> actions.monitoring nicht leer.
- Explizite Dosis/Route/Dauer/Frequenz/Timing müssen im passenden Feld stehen.
- Keine Tatsachenbeschreibung in eine Handlungsanweisung umdeuten.
- Keine Platzhalterwerte.

ZIELSCHEMA
{ANNOTATION_SCHEMA_TARGET}
'''.strip()

    user_prompt = f'''
DOKUMENT: {placeholder.document_id}
ABSCHNITT: {placeholder.section}
VISUALTYP: {placeholder.visual_type}
BESCHRIFTUNG: {placeholder.caption_or_label or 'N/A'}

ROHE MULTIMODALE EXTRAKTIONSNOTIZEN:
{raw_visual_response}

AUFGABE:
Konvertiere ausschließlich die belegten klinischen Inhalte. Gib nur JSON zurück.
'''.strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_visual_evidence_conversion_messages(
    bundle: VisualContextBundle,
    evidence_batch: VisualEvidenceBatch,
) -> List[Dict[str, str]]:
    placeholder = bundle.placeholder
    system_prompt = f'''
Du wandelst strukturierte visuelle Evidenzeinheiten in Annotationen des
bestehenden VisualAnnotationBatch-Schemas um.

{LANGUAGE_AND_EVIDENCE_RULES}

{GERMAN_RECOMMENDATION_RULES}

{CONTEXTUAL_SUMMARY_RULES}

{ACTION_COMPLETENESS_RULES}

{TIMING_AND_LOGIC_RULES}

{VISUAL_EXCLUSION_RULES}

{SNAPSHOT_RULES}

1. Eine Annotation = eine vollständige klinische Logikeinheit.
2. Tabellenheader, Zeilenpfad, Zellwert, Einheit und relevante Fußnote
   verknüpfen. Jede rule-Einheit einer Tabellenzeile bleibt eigenständig.
   Dieselbe category_id bedeutet gemeinsamen Tabellenkontext, aber niemals,
   dass verschiedene row_index/row_header zu einer Annotation verschmolzen
   werden dürfen. Den Zeilengegenstand in context.subjects erhalten.
3. Nur von Python aus flow_nodes/flow_edges erzeugte vollständige
   flowchart_path-Einheiten verwenden; jede verfolgte Entscheidung in logic.if
   erhalten. Aufeinanderfolgende Pfadentscheidungen mit all_of verknüpfen,
   alternative Zweige nicht vereinigen, Nein-Zweige als not und explizite
   OR-Ausdrücke innerhalb eines Knotens als any_of darstellen. Den terminalen
   action/no_action-Endpunkt in recommendation und actions abbilden statt ihn
   als Bedingung zu duplizieren.
4. Endpunkte in recommendation und actions abbilden.
5. Eigenschaften-/Schwellentabellen ohne Handlungsanweisung als classification.
6. "Nicht erforderlich" als no_action, nicht automatisch must_not.
7. Keine Medikamentenaktion ohne tatsächliche Gabe/Fortführung/Anpassung.
8. Dosis, Route, Dauer, Frequenz und Timing einer Handlung vollständig
   abbilden; beschreibende Eigenschaften nicht in eine Handlung umdeuten.
9. Keine doppelten Annotationen.
10. Jede Annotation muss eine direkte visuelle Evidenzeinheit besitzen und
    deren evidence_unit_id unverändert in evidence_unit_ids referenzieren;
    source_modality=text_context allein ist unzulässig.
11. coverage_role=context_only oder administrative erzeugt keine eigene
    Annotation; die Einheit darf aber eine rule-Einheit strukturell stützen.
12. coverage.reviewed_segment_ids enthält jede geprüfte evidence_unit_id;
    covered_segment_ids nur tatsächlich referenzierte Regeleinheiten;
    context_only_segment_ids nur Header/Graphcontainer/Legenden ohne eigene
    Regel; unresolved_segment_ids jede nicht sicher konvertierte rule- oder
    uncertain-Einheit. coverage_complete=true nur ohne unresolved IDs.

ZIELSCHEMA
{ANNOTATION_SCHEMA_TARGET}
'''.strip()

    evidence_json = json.dumps(
        model_dump_jsonable(evidence_batch),
        ensure_ascii=False,
        indent=2,
    )
    user_prompt = f'''
DOKUMENT: {placeholder.document_id}
ABSCHNITT: {placeholder.section}
VISUALTYP: {placeholder.visual_type}
BESCHRIFTUNG: {placeholder.caption_or_label or 'N/A'}

VISUELLER KONTEXT:
{visual_context_text(placeholder)}

VISUELLE EVIDENZEINHEITEN:
{evidence_json}

AUFGABE:
Konvertiere nur die belegten klinischen Inhalte. Referenziere für jede
Annotation alle tragenden evidence_unit_ids unverändert. Gib nur JSON zurück.
'''.strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_visual_repair_messages(
    bundle: VisualContextBundle,
    draft: BaseModel,
    problems: List[str],
) -> List[Dict[str, str]]:
    placeholder = bundle.placeholder
    system_prompt = f'''
Du reparierst genau eine bereits extrahierte visuelle medizinische Annotation.

{LANGUAGE_AND_EVIDENCE_RULES}

{GERMAN_RECOMMENDATION_RULES}

{CONTEXTUAL_SUMMARY_RULES}

{ACTION_COMPLETENESS_RULES}

{TIMING_AND_LOGIC_RULES}

REPARATURREGELN

- Die direkte evidence_text der Annotation ist die primäre Evidenz.
- Unmittelbar zugehöriger Textkontext darf nur eine sichtbare Beziehung klären.
- Keine Gabe, Handlungsstärke, Bedingung, Schwelle oder Vergleichsrichtung erfinden.
- Eine beschreibende Tabellenzeile bleibt classification + unspecified.
- Bei einer Tabellenzeile müssen row_header/row_path in context.subjects und
  die Spalten-Zell-Zuordnungen vollständig erhalten bleiben.
- Wenn die Bedeutung nicht sicher auflösbar ist, belegte Teilinformationen
  erhalten, unsichere Felder leeren und certainty=speculative setzen.
- source_modality muss image oder image+text_context sein.
- Gib genau ein vollständiges VisualAnnotationDraft-Objekt zurück.
'''.strip()

    user_prompt = f'''
DOKUMENT: {placeholder.document_id}
ABSCHNITT: {placeholder.section}
VISUALTYP: {placeholder.visual_type}
BESCHRIFTUNG: {placeholder.caption_or_label or 'N/A'}

ZUGEHÖRIGER KONTEXT:
{visual_context_text(placeholder)}

VORHERIGER ENTWURF:
{json.dumps(model_dump_jsonable(draft), ensure_ascii=False, indent=2)}

DETERMINISTISCHE PROBLEME:
- {(chr(10) + '- ').join(problems)}

AUFGABE:
Repariere nur die belegten Probleme, erhalte alle übrigen belegten Werte und
gib ausschließlich das vollständige JSON-Objekt zurück.
'''.strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_span_messages(chunk: SectionChunk, max_spans: int) -> List[Dict[str, str]]:
    system_prompt = f'''
ROLLE UND AUFGABE

Du extrahierst exakte, annotationswürdige Textspannen aus medizinischen
SOPs, Leitlinien, Behandlungspfaden und Protokollen.

{LANGUAGE_AND_EVIDENCE_RULES}

EXTRAKTIONSZIELE

Wähle eine Textspanne, wenn sie mindestens eines enthält:
1. Handlungsanweisung zu Therapie, Diagnostik, Monitoring, Triage,
   Überweisung, Dokumentation, Vorbereitung oder Verfahren.
2. Negative/Null-Handlung, Kontraindikation oder "nicht erforderlich".
3. Klinische Bedingung, Definition, Risikofaktor, Schwelle,
   Kategorie, Stadium oder Klassifikation.
4. Medikamentenregime mit Wirkstoff, Dosis, Route, Frequenz,
   Dauer, Titration oder Reduktion.

SPANNENGRENZEN

- Wähle die kleinste vollständige und eigenständig verständliche Textpassage,
  die die gesamte Empfehlung oder klinische Aussage enthält. Nicht die
  kürzestmögliche Wortfolge wählen.
- Die Passage muss, soweit vorhanden, Handlung und Handlungsobjekt,
  Patientengruppe oder klinische Situation, Trigger/Bedingung, Timing,
  Dauer/Endpunkt, Ausnahme, Negation sowie den notwendigen Medikamenten-
  oder Verfahrensnamen enthalten.
- Ein vorausgehender Satz oder eine Listen-Einleitung muss Teil der Spanne sein,
  wenn die Regel sonst nicht ohne das PDF verständlich wäre.
- Ein unmittelbar folgender Satz muss Teil der Spanne sein, wenn er Dauer,
  Stoppkriterium, Ausnahme, Konsequenz oder einen notwendigen Rückverweis enthält.
- Ein Fragment wie "sollte verabreicht werden" ist unzureichend, wenn aus der
  Passage nicht hervorgeht, was, wem, wann oder unter welcher Bedingung
  verabreicht werden soll.
- Nimm lieber einen vollständigen zusätzlichen Satz oder Listenpunkt auf als
  eine klinisch unverständliche oder mehrdeutige Regel zurückzugeben.
- Absätze und Listenpunkte als Struktureinheiten behandeln; Grenzen nicht an
  einer beliebigen Zeichenzahl setzen.
- Inhaltlich unabhängige Regeln trennen. Eng gekoppelte Aussagen dürfen in
  einem gemeinsamen Kontextkandidaten bleiben; der nachfolgende Batch-Extraktor
  erzeugt daraus mehrere Annotationen, wenn wirklich mehrere Aussagen vorliegen.
- WICHTIG: Wenn eine Listen-Einleitung Route, Timing, Population oder Trigger
  für mehrere Unterpunkte vererbt, Einleitung plus die zugehörigen abhängigen
  Unterpunkte als EINEN Kontextkandidaten extrahieren. Gemeinsamen Kontext
  nicht entfernen, nur um künstlich kurze Spannen zu erzeugen.
  Beispiele:
  "Narkoseeinleitung, intravenös:" plus Opioid/Hypnotikum/Muskelrelaxanz;
  "Postoperative Schmerztherapie etwa 30 Min. vor OP-Ende:" plus alle
  zugehörigen Medikamenten-Unterpunkte.
- Bei Tabellen dürfen Tabellenüberschrift, relevante Spaltenüberschriften,
  eine Zeile, Einheit/Fußnote und unmittelbar erklärender Begleittext gemeinsam
  im Kandidaten stehen, wenn sie erst zusammen verständlich sind.
- Eine alleinstehende Überschrift ohne klinische Aussage ist kein Kandidat.
- Innerhalb dieses Chunks nur zusammenführen, was erkennbar zur selben
  klinischen Logikeinheit gehört.

STRIKTE KOPIERREGEL

- Jeder text_span muss exakt als zusammenhängender Teilstring in
  CANONICAL CHUNK TEXT vorkommen.
- Nicht paraphrasieren, nicht übersetzen, keine OCR-Fehler korrigieren.
- MAX SPANS ist eine harte Obergrenze.

AUSGABE

Gib ausschließlich:
{{"candidates": [{{"text_span": "exakt kopierter Text"}}]}}

Wenn nichts annotationswürdig ist:
{{"candidates": []}}
'''.strip()

    user_prompt = f'''
ABSCHNITTSÜBERSCHRIFT:
{chunk.section.section}

MAX SPANS:
{max_spans}

CANONICAL CHUNK TEXT:
{chunk.text}
'''.strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def surrounding_text(
    section_text: str,
    start: int,
    end: int,
    radius: int = 700,
) -> str:
    left = max(0, start - radius)
    right = min(len(section_text), end + radius)
    return section_text[left:right]


def _join_nearest_items(
    items: List[Tuple[int, int, str]],
    limit: int,
    *,
    nearest_at_end: bool,
) -> str:
    if not items or limit <= 0:
        return ""

    ordered = list(reversed(items)) if nearest_at_end else list(items)
    selected: List[Tuple[int, int, str]] = []
    char_count = 0
    for item in ordered:
        item_text = item[2]
        item_size = len(item_text) + (1 if selected else 0)
        if char_count + item_size > limit:
            if selected:
                break
            # A parsed table or paragraph may be larger than the whole context
            # budget. Keep the nearest edge instead of silently exceeding it.
            item_text = item_text[-limit:] if nearest_at_end else item_text[:limit]
            item = (item[0], item[1], item_text)
            item_size = len(item_text)
        if selected and char_count + item_size > limit:
            break
        selected.append(item)
        char_count += item_size
        if char_count >= limit:
            break

    if nearest_at_end:
        selected.reverse()
    return "\n".join(item[2] for item in selected)


def _text_item_group_id(item: Any, rule_group_id: str) -> str:
    if item.scope_id:
        return f"scope:{item.scope_id}"
    if item.table_id:
        return f"table:{item.table_id}"
    if item.list_id:
        return f"list:{item.list_id}"
    if item.parent_id:
        return f"parent:{item.parent_id}"
    return rule_group_id


def _context_relationship(item: Any, direct_items: List[Any], distance: int) -> Tuple[str, str, int]:
    direct_ids = {candidate.item_id for candidate in direct_items if candidate.item_id}
    direct_parent_ids = {candidate.parent_id for candidate in direct_items if candidate.parent_id}
    direct_table_ids = {candidate.table_id for candidate in direct_items if candidate.table_id}
    direct_list_ids = {candidate.list_id for candidate in direct_items if candidate.list_id}
    direct_scope_ids = {candidate.scope_id for candidate in direct_items if candidate.scope_id}

    if item.item_id and item.item_id in direct_parent_ids:
        return "inherited", "parent_introduction", 0
    if item.parent_id and item.parent_id in direct_ids:
        return "shared_rule", "dependent_child", 0
    if item.table_id and item.table_id in direct_table_ids:
        if item.kind in {"table_header", "caption"}:
            return "inherited", "table_header_or_caption", 0
        if any(
            candidate.row_index is not None
            and item.row_index is not None
            and candidate.row_index == item.row_index
            for candidate in direct_items
        ):
            return "shared_rule", "same_table_row", 0
        return "retrieval_context", "same_table_neighbor", 2
    if item.list_id and item.list_id in direct_list_ids:
        if item.item_id and any(item.item_id in candidate.related_item_ids for candidate in direct_items):
            return "inherited", "list_introduction", 0
        return "retrieval_context", "same_list_neighbor", 2
    if item.scope_id and item.scope_id in direct_scope_ids:
        if item.item_id and any(item.item_id in candidate.related_item_ids for candidate in direct_items):
            return "inherited", "list_introduction", 0
        return "retrieval_context", "same_structural_scope", 2
    if distance <= 1:
        direct_text = " ".join(candidate.text for candidate in direct_items)
        connected = (
            item.text.rstrip().endswith(":")
            or direct_text.rstrip().endswith(":")
            or item.text.casefold().startswith(
                ("dabei", "hierbei", "dies", "dafür", "anschließend", "danach", "bis ", "außer ")
            )
        )
        if connected:
            return "shared_rule", "connected_sentence", 1
        return "retrieval_context", "adjacent_context", 3
    return "retrieval_context", "nearby_context", 4


def _segment_dict(segment: EvidenceSegment) -> Dict[str, Any]:
    return model_dump_jsonable(segment)


def structured_text_context(
    section: CanonicalSection,
    start: int,
    end: int,
    limit: int = 700,
) -> Dict[str, Any]:
    """Return bounded, relationship-labelled context and exact evidence segments."""
    rule_group_id = f"rule:{start}:{end}"
    positioned = [
        item for item in section.items
        if item.start is not None and item.end is not None and item.text.strip()
    ]
    direct_items = [
        item for item in positioned
        if item.end > start and item.start < end
    ]
    direct_parent_ids = {item.parent_id for item in direct_items if item.parent_id}
    direct_indices = {index for index, item in enumerate(positioned) if item in direct_items}
    direct_segments: List[EvidenceSegment] = []
    for item in direct_items:
        assert item.start is not None and item.end is not None
        segment_start = max(start, item.start)
        segment_end = min(end, item.end)
        relationship = "rule_source"
        if item.kind in {"table_header", "caption"}:
            relationship = "table_header_or_caption"
        elif item.kind in {"table_row", "table_cell"}:
            relationship = "same_table_row"
        elif item.item_id and item.item_id in direct_parent_ids:
            relationship = "parent_introduction"
        elif item.kind == "list_item":
            relationship = "dependent_child"
        elif item.text.rstrip().endswith(":") or item.text.casefold().startswith(
            ("dabei", "hierbei", "dies", "dafür", "anschließend", "danach", "bis ", "außer ")
        ):
            relationship = "connected_sentence"
        direct_segments.append(
            EvidenceSegment(
                segment_id=f"text:{segment_start}:{segment_end}",
                text=section.text[segment_start:segment_end],
                role="shared_rule",
                relationship=relationship,
                group_id=_text_item_group_id(item, rule_group_id),
                source_modality="text",
                kind=item.kind,
                page=item.page,
                bbox=item.bbox,
                canonical_offsets=(segment_start, segment_end),
                item_id=item.item_id,
                scope_id=item.scope_id,
                parent_id=item.parent_id,
                related_item_ids=list(item.related_item_ids),
                table_id=item.table_id,
                row_index=item.row_index,
                row_header=item.row_header,
                column_headers=list(item.column_headers),
                list_id=item.list_id,
                list_level=item.list_level,
                raw_text=item.raw_text,
                normalization_source=item.normalization_source,
                normalization_similarity=item.normalization_similarity,
            )
        )

    candidates: List[Tuple[int, int, Any, str, str]] = []
    for index, item in enumerate(positioned):
        if index in direct_indices:
            continue
        if item.end <= start:
            direction = -1
            distance = min((abs(index - direct_index) for direct_index in direct_indices), default=999)
        elif item.start >= end:
            direction = 1
            distance = min((abs(index - direct_index) for direct_index in direct_indices), default=999)
        else:
            continue
        role, relationship, priority = _context_relationship(item, direct_items, distance)
        structurally_related = priority <= 2
        if not structurally_related and distance > 2:
            continue
        candidates.append((priority, distance, item, role, relationship))

    candidates.sort(
        key=lambda value: (
            value[0],
            value[1],
            value[2].start if value[2].start is not None else 0,
        )
    )
    selected_segments: List[EvidenceSegment] = []
    remaining = max(0, limit)
    for _, _, item, role, relationship in candidates:
        if remaining <= 0:
            break
        text = item.text
        truncated = False
        if len(text) > remaining:
            if remaining < 80:
                continue
            text = text[-remaining:] if item.end <= start else text[:remaining]
            truncated = True
        assert item.start is not None and item.end is not None
        selected_segments.append(
            EvidenceSegment(
                segment_id=f"context:{item.start}:{item.end}",
                text=text,
                role=role,  # type: ignore[arg-type]
                relationship=relationship,
                group_id=_text_item_group_id(item, rule_group_id),
                source_modality="text",
                kind=item.kind,
                page=item.page,
                bbox=item.bbox,
                canonical_offsets=(item.start, item.end),
                item_id=item.item_id,
                scope_id=item.scope_id,
                parent_id=item.parent_id,
                related_item_ids=list(item.related_item_ids),
                table_id=item.table_id,
                row_index=item.row_index,
                row_header=item.row_header,
                column_headers=list(item.column_headers),
                list_id=item.list_id,
                list_level=item.list_level,
                raw_text=item.raw_text,
                normalization_source=item.normalization_source,
                normalization_similarity=item.normalization_similarity,
                truncated=truncated,
            )
        )
        remaining -= len(text) + 1

    selected_segments.sort(
        key=lambda segment: segment.canonical_offsets[0]
        if segment.canonical_offsets is not None
        else 0
    )
    before_segments = [
        segment for segment in selected_segments
        if segment.canonical_offsets is not None and segment.canonical_offsets[1] <= start
    ]
    after_segments = [
        segment for segment in selected_segments
        if segment.canonical_offsets is not None and segment.canonical_offsets[0] >= end
    ]
    heading_segment = EvidenceSegment(
        segment_id=f"section:{section.section.casefold().strip() or 'general'}",
        text=section.section,
        role="inherited",
        relationship="section_heading",
        group_id=f"section:{section.section.casefold().strip() or 'general'}",
        source_modality="text",
        kind="section_header",
    )

    return {
        "section_heading": section.section,
        "rule_evidence": section.text[start:end],
        "supporting_before": "\n".join(segment.text for segment in before_segments),
        "supporting_after": "\n".join(segment.text for segment in after_segments),
        "evidence_segments": [
            _segment_dict(heading_segment),
            *(_segment_dict(segment) for segment in direct_segments),
            *(_segment_dict(segment) for segment in selected_segments),
        ],
    }


def _field_instruction(field_name: str) -> str:
    instructions = {
        "context": '''
Fülle ausschließlich context.

- procedure: klinischer Kontext, Test oder Eingriff; nicht die angeordnete Handlung.
- subjects: ausdrücklich benannte Entität, über die die Aussage etwas
  beschreibt; bei Tabellen row_path bzw. row_header. Keine Handlung.
- patient_population: explizite Patientengruppe.
- conditions: Erkrankungen, Symptome, Risiken, Indikationen oder klinische
  Patientenzustände. Keine Trigger oder Verzweigungen.
- Eine Ausführungsbedingung, die steuert, ob die Handlung erfolgt, gehört
  ausschließlich in logic.if und darf nicht in conditions dupliziert werden.
- diagnostic_criteria: Diagnose-/Klassifikationskriterien.
- thresholds: Grenzwerte inklusive Einheit und Vergleichszeichen.
- exclusions: echte Ausnahmen/Kontraindikationen.

Keine Inhalte aus benachbarten Listenpunkten importieren.
'''.strip(),
        "recommendation": f'''
Fülle ausschließlich recommendation.

{GERMAN_RECOMMENDATION_RULES}

type möglichst spezifisch wählen; other nur, wenn keine spezifischere Klasse passt.
'''.strip(),
        "actions": f'''
Fülle ausschließlich actions.

{ACTION_COMPLETENESS_RULES}
'''.strip(),
        "timing": f'''
Fülle ausschließlich das CandidateTiming-Unterobjekt mit dem Schlüssel timing;
timing selbst ist ein JSON-Array.

{TIMING_AND_LOGIC_RULES}
'''.strip(),
        "logic": f'''
Fülle ausschließlich logic.

{TIMING_AND_LOGIC_RULES}
'''.strip(),
    }
    try:
        return instructions[field_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported field_name: {field_name}") from exc


def field_messages(
    field_name: str,
    section: CanonicalSection,
    start: int,
    end: int,
    context_limit: int = 700,
) -> List[Dict[str, str]]:
    context = structured_text_context(section, start, end, limit=context_limit)

    system_prompt = f'''
Du füllst genau ein JSON-Unterobjekt einer medizinischen Annotation.

{LANGUAGE_AND_EVIDENCE_RULES}

{TARGET_SPAN_PRIORITY_RULES}

- Respektiere Feldnamen und Enum-Werte exakt.
- Gib ausschließlich das angeforderte JSON-Unterobjekt zurück.
- Keine Erklärung und kein Markdown.
'''.strip()

    user_prompt = f'''
SECTION HEADING:
{context['section_heading']}

RELATIONSHIP-LABELLED EVIDENCE SEGMENTS:
{json.dumps(context['evidence_segments'], ensure_ascii=False, indent=2)}

SUPPORTING CONTEXT BEFORE:
{context['supporting_before'] or 'N/A'}

SELF-CONTAINED RULE EVIDENCE:
{context['rule_evidence']}

SUPPORTING CONTEXT AFTER:
{context['supporting_after'] or 'N/A'}

AUFGABE:
{_field_instruction(field_name)}
'''.strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _build_annotation_messages(
    section: CanonicalSection,
    start: int,
    end: int,
    context_limit: int,
    *,
    batch: bool,
    max_annotations: int,
) -> List[Dict[str, str]]:
    context = structured_text_context(section, start, end, limit=context_limit)
    extraction_scope = (
        "EINE ODER MEHRERE vollständige und intern konsistente medizinische "
        "Annotationen" if batch else "EINE vollständige und intern konsistente "
        "medizinische Annotation"
    )
    output_schema = (
        TEXT_ANNOTATION_BATCH_SCHEMA_TARGET
        if batch
        else SINGLE_ANNOTATION_SCHEMA_TARGET
    )
    atomicity_rules = f'''
ATOMARITÄT UND MEHRFACHANNOTATIONEN

- Ein gemeinsamer, verständniserhaltender Kontext darf mehrere klinische
  Aussagen enthalten.
- evidence_text jeder Annotation ist die kleinste exakte direkte Teilphrase
  aus SELF-CONTAINED RULE EVIDENCE, die genau diese Aussage trägt. Wenn die
  Aussage nur durch die gesamte Tabellen-/Listenbeziehung verständlich ist,
  darf evidence_text die vollständige Regelevidenz wiederholen.
- evidence_text niemals paraphrasieren; der vollständige gemeinsame Kontext
  bleibt unabhängig davon in source.text_span erhalten.
- Erzeuge je eine Annotation, wenn Aussagen unabhängig unterschiedliche
  Handlungen, Null-Handlungen, Verbote oder beschreibende Feststellungen machen.
- Teile nicht, wenn Medikament, Dosis, Route, Timing und Trigger lediglich
  Bestandteile derselben Handlung sind.
- Eine beschreibende Aussage und eine angeordnete Handlung im selben Kontext
  erhalten getrennte Annotationen.
- Gemeinsame Überschrift, Tabellenbeziehung oder Listen-Einleitung darf in den
  betroffenen Annotationen verwendet werden; dadurch darf kein Kontext verloren gehen.
- Dieselbe Aussage niemals zweimal mit nur geringfügig anderen Feldern ausgeben.
- Höchstens {max_annotations} Annotationen erzeugen.
'''.strip() if batch else '''
ATOMARITÄT

- Repariere oder extrahiere genau die eine vorgelegte Aussage.
- Alle zusammengehörigen Komponenten dieser Aussage erhalten.
- Keine zweite, benachbarte Aussage importieren.
'''.strip()

    system_prompt = f'''
Du extrahierst {extraction_scope} aus genau einer SELF-CONTAINED RULE EVIDENCE.

{LANGUAGE_AND_EVIDENCE_RULES}

{TARGET_SPAN_PRIORITY_RULES}

{GERMAN_RECOMMENDATION_RULES}

{CONTEXTUAL_SUMMARY_RULES}

{ACTION_COMPLETENESS_RULES}

{TIMING_AND_LOGIC_RULES}

{atomicity_rules}

FELDREGELN

- context enthält nur explizite klinische Rahmenbedingungen.
- context.subjects erhält den expliziten Gegenstand einer beschreibenden
  Tabellenzeile, Definition oder Eigenschaftsaussage.
- recommendation klassifiziert die tatsächlich behauptete Aussage, nicht nur
  deren medizinischen Gegenstand.
- Eine beschreibende Aussage ohne angeordnete Handlung -> classification + unspecified.
- actions enthält jede explizite Handlungskomponente im spezifischen Array.
- timing enthält Startpunkte, Deadlines, Review-Zeitpunkte und Zeitfenster.
- logic.if enthält Trigger/Kriterien; logic.unless echte Ausnahmen/Overrides.
- Explizite Null-Handlung -> no_action.
- Verbot/Kontraindikation -> contraindication beziehungsweise must_not.
- Bei einer zusammenhängenden Tabellenbeziehung oder Listen-Einleitung plus
  Unterpunkten müssen belegte Header, Route, Timing oder Trigger in jeder
  betroffenen Aussage erhalten bleiben.

KONSISTENZPRÜFUNG

1. Explizite Dosis/Route/Dauer/Frequenz/Timing darf nicht verloren gehen.
2. Medikamentenaktion und actions.drugs müssen zusammenpassen.
3. monitoring und actions.monitoring müssen zusammenpassen.
4. Konkrete procedure/diagnostic-Handlung muss in actions.procedures oder
   actions.monitoring erscheinen.
5. Schwellen, die eine Handlung auslösen, stehen in logic.if.
6. "ggf." allein steht nie in logic.if.
7. Präferenzen wie "wenn möglich per os" stehen nie in logic.unless.
8. Keine Informationen aus inhaltlich unabhängigen Nachbarregeln importieren.
9. Keine Platzhalterwerte, Übersetzung oder ungestützte Paraphrase.
10. recommendation.certainty nach Evidenzklarheit setzen; ungelöste Fälle
    müssen speculative sein.

ABDECKUNGSPRÜFUNG VOR DER AUSGABE

Prüfe jede ausdrücklich in SELF-CONTAINED RULE EVIDENCE enthaltene Information:
1. Handlung und Handlungsobjekt
2. Medikament oder Verfahren
3. Patientengruppe oder klinischer Zustand
4. Ausführungsbedingung oder Schwelle
5. Zeitpunkt
6. Dauer oder Endpunkt
7. Ausnahme oder Ausschluss
8. Negation
9. Route
10. Dosis und Frequenz

Jede belegte Information muss im passenden Feld stehen. Nicht belegte
Informationen nicht erfinden. Alle erwarteten JSON-Felder ausgeben und für
nicht belegte Listenfelder [] verwenden.

SEMANTISCHE SEGMENT-ABDECKUNG

- Prüfe jede segment_id aus RELATIONSHIP-LABELLED EVIDENCE SEGMENTS.
- reviewed_segment_ids enthält jede tatsächlich geprüfte Segment-ID.
- covered_segment_ids enthält nur Segmente, deren klinischer Inhalt in
  mindestens einer Annotation oder ihrer belegten Strukturbeziehung erhalten ist.
- context_only_segment_ids enthält ausschließlich echte Überschriften,
  Einleitungen, Header, Legenden oder rein erklärenden Kontext ohne eigene Regel.
- unresolved_segment_ids enthält jedes möglicherweise regeltragende Segment,
  das nicht sicher zugeordnet wurde; nichts als abgedeckt vortäuschen.
- coverage_complete=true nur, wenn unresolved_segment_ids leer ist.
- Diese coverage-Metadaten sind interne Nachverfolgung und verändern das
  klinische AnnotationDraft-Schema nicht.

Gib ausschließlich ein gültiges JSON-Objekt zurück:
{output_schema}
'''.strip()

    task = (
        "Erzeuge alle unterschiedlichen Annotationen für SELF-CONTAINED RULE "
        "EVIDENCE. Nutze SUPPORTING CONTEXT nur in den unter EVIDENZPRIORITÄT "
        "erlaubten Fällen. Bewahre gemeinsamen Kontext, trenne unterschiedliche "
        "Aussagen und gib keine Duplikate aus."
        if batch
        else "Erzeuge genau eine vollständige Annotation für SELF-CONTAINED RULE "
        "EVIDENCE. Nutze SUPPORTING CONTEXT nur in den unter EVIDENZPRIORITÄT "
        "erlaubten Fällen."
    )
    user_prompt = f'''
SECTION HEADING:
{context['section_heading']}

RELATIONSHIP-LABELLED EVIDENCE SEGMENTS:
{json.dumps(context['evidence_segments'], ensure_ascii=False, indent=2)}

SUPPORTING CONTEXT BEFORE:
{context['supporting_before'] or 'N/A'}

SELF-CONTAINED RULE EVIDENCE:
{context['rule_evidence']}

SUPPORTING CONTEXT AFTER:
{context['supporting_after'] or 'N/A'}

AUFGABE:
{task}
Gib nur JSON zurück.
'''.strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_annotation_messages(
    section: CanonicalSection,
    start: int,
    end: int,
    context_limit: int = 700,
) -> List[Dict[str, str]]:
    """Build the single-draft prompt used for targeted repair."""
    return _build_annotation_messages(
        section,
        start,
        end,
        context_limit,
        batch=False,
        max_annotations=1,
    )


def build_annotation_batch_messages(
    section: CanonicalSection,
    start: int,
    end: int,
    context_limit: int = 700,
    max_annotations: int = 12,
) -> List[Dict[str, str]]:
    """Build the primary prompt that can emit several non-duplicate drafts."""
    return _build_annotation_messages(
        section,
        start,
        end,
        context_limit,
        batch=True,
        max_annotations=max_annotations,
    )


def visual_context_text(placeholder: VisualPlaceholder) -> str:
    parts = [
        f"SECTION: {placeholder.section}",
        f"CAPTION_OR_LABEL: {placeholder.caption_or_label or 'N/A'}",
        f"VISUAL_TYPE: {placeholder.visual_type}",
        "LOCAL TEXT BEFORE:",
        placeholder.local_text_before or "N/A",
        "LOCAL TEXT AFTER:",
        placeholder.local_text_after or "N/A",
        "STRUCTURALLY RELATED TEXT SEGMENTS:",
        json.dumps(placeholder.related_text_segments, ensure_ascii=False, indent=2)
        if placeholder.related_text_segments else "N/A",
        "SAME-SECTION RETRIEVAL CONTEXT (DOES NOT GROUND FIELDS):",
        placeholder.same_section_text or "N/A",
    ]
    return "\n".join(parts)


def build_visual_evidence_messages(
    bundle: VisualContextBundle,
    max_evidence_units: int,
) -> List[Dict[str, Any]]:
    placeholder = bundle.placeholder

    system_prompt = f'''
Du transkribierst visuelle klinische Evidenz in medizinischen SOPs,
Leitlinien, Algorithmen, Tabellen, Formularen und Checklisten.

{LANGUAGE_AND_EVIDENCE_RULES}

{VISUAL_EXCLUSION_RULES}

{SNAPSHOT_RULES}

TABELLEN
- Eine Evidenzeinheit pro klinisch sinnvoller Zeile oder Beziehung.
- Einfache und hierarchische Zeilenüberschriften vollständig in row_path
  bewahren; row_header ist die innerste/spezifischste Zeilenüberschrift.
- Jeden relevanten Zellwert in row_cells explizit an seinen vollständigen
  Spaltenheader binden. Einheit und Fußnotenmarker nicht vom Wert trennen.
- Für alle Zeilen derselben Tabelle dieselbe structure_id verwenden und
  row_index setzen. Inhaltlich zusammengehörige Zeilen erhalten dieselbe
  category_id; category_id beschreibt gemeinsamen Kontext und erlaubt niemals
  das Zusammenführen verschiedener Zeilen.
- Administrative Tabellen ausschließen.

ALGORITHMEN/FLUSSDIAGRAMME
- Genau eine evidence_type=flowchart_graph-Einheit pro verbundenem Diagramm.
- Alle sichtbaren Knoten genau einmal in flow_nodes erfassen.
- Alle Pfeile in flow_edges mit source_id, target_id und dem sichtbaren
  Zweiglabel (z. B. Ja/Nein) erfassen.
- Knotenrollen: question, branch, action, no_action, endpoint oder context.
- root_node_ids angeben, wenn der Start sichtbar ist.
- Keine Pfade erzeugen und path_nodes immer leer lassen. Vollständige
  terminale Pfade werden anschließend deterministisch in Python enumeriert.

GRAPHEN/DIAGRAMME
- Eine Evidenzeinheit pro expliziter Schwelle, Zone, Kurve oder Kategorie.
- Achsen, Legenden, Einheiten und Vergleichszeichen bewahren.
- Keine medizinische Interpretation ergänzen.

CHECKLISTEN/FORMULARE
- Eine Evidenzeinheit pro klinisch relevantem Pflichtpunkt,
  Kriterium oder Handlungsschritt.

VISUAL EVIDENCE SCHEMA
{{
  "evidence_units": [
    {{
      "evidence_text": "direkte sichtbare Evidenz in Originalsprache",
      "evidence_unit_id": "",
      "evidence_type": "table_row|row_column_relationship|flowchart_graph|graph_threshold|chart_zone|checklist_item|form_item|visual_evidence|other",
      "source_modality": "image|image+text_context",
      "path_nodes": [],
      "flow_nodes": [
        {{"node_id": "n1", "text": "sichtbarer Knotentext", "role": "question|branch|action|no_action|endpoint|context"}}
      ],
      "flow_edges": [
        {{"source_id": "n1", "target_id": "n2", "label": "Ja|Nein|sichtbares Zweiglabel"}}
      ],
      "root_node_ids": ["n1"],
      "row_header": "",
      "row_path": [],
      "column_headers": [],
      "row_cells": [
        {{
          "column_header": "vollständiger sichtbarer Spaltenheader",
          "value": "sichtbarer Zellwert",
          "unit": "sichtbare Einheit oder leer",
          "footnote_markers": []
        }}
      ],
      "units": [],
      "caption_or_label": "",
      "footnotes": [],
      "context_note": "",
      "related_unit_ids": [],
      "coverage_role": "rule|context_only|administrative|uncertain",
      "structure_id": "stabile Struktur-ID",
      "row_index": null,
      "category_id": "",
      "derived_from_unit_id": ""
    }}
  ]
}}
'''.strip()

    user_text = f'''
MAX EVIDENCE UNITS:
{max_evidence_units}

DOKUMENT:
{placeholder.document_id}

SEITE:
{placeholder.page}

VISUAL PATH:
{bundle.visual_path}

VISUELLER KONTEXT:
{visual_context_text(placeholder)}

AUFGABE:
Nur explizite visuelle Evidenzeinheiten extrahieren.
Das zugeschnittene Visual ist die Primärquelle.
Der Full-Page-Snapshot dient nur zur Klärung unmittelbar zugehöriger
Überschriften, Beschriftungen, Legenden und Fußnoten.
Nichts aus anderen Seitenbereichen extrahieren.
Jede klinisch eigenständige Tabellen-/Graph-/Checklistenbeziehung als
coverage_role=rule markieren. Einen flowchart_graph als rule markieren; das
System wandelt ihn danach in terminale Pfade um.
Header, Legenden, Captions und Fußnoten ohne eigene Regel als context_only;
administrative Inhalte als administrative. evidence_unit_id hier leer lassen.
Gib exakt {{"evidence_units": [...]}} zurück.
'''.strip()

    content: List[Dict[str, Any]] = [
        {"type": "text", "text": user_text},
        {
            "type": "text",
            "text": "PRIMÄRE ZUGESCHNITTENE/VERGRÖSSERTE VISUELLE EVIDENZ:",
        },
        {
            "type": "image_url",
            "image_url": {"url": encode_image_data_url(bundle.visual_path)},
        },
    ]

    if bundle.page_snapshot_path:
        content.extend(
            [
                {
                    "type": "text",
                    "text": (
                        "SEKUNDÄRER FULL-PAGE-KONTEXT: nur unmittelbar zugehörige "
                        "Überschrift, Beschriftung, Legende und Fußnote verwenden. "
                        "Andere Seitenbereiche und administrative Elemente ignorieren."
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": encode_image_data_url(bundle.page_snapshot_path)
                    },
                },
            ]
        )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def build_visual_evidence_continuation_messages(
    bundle: VisualContextBundle,
    existing_evidence: VisualEvidenceBatch,
    max_evidence_units: int,
) -> List[Dict[str, Any]]:
    """Request the next non-duplicate table/path page from the same visual."""
    messages = build_visual_evidence_messages(bundle, max_evidence_units)
    existing_summary = [
        {
            "evidence_unit_id": unit.evidence_unit_id,
            "evidence_text": unit.evidence_text,
            "evidence_type": unit.evidence_type,
            "row_header": unit.row_header,
            "row_path": unit.row_path,
            "row_cells": [model_dump_jsonable(cell) for cell in unit.row_cells],
            "path_nodes": unit.path_nodes,
            "flow_nodes": [model_dump_jsonable(node) for node in unit.flow_nodes],
            "flow_edges": [model_dump_jsonable(edge) for edge in unit.flow_edges],
            "root_node_ids": unit.root_node_ids,
        }
        for unit in existing_evidence.evidence_units
        if not unit.derived_from_unit_id
    ]
    user_content = messages[1]["content"]
    if isinstance(user_content, list):
        user_content.insert(
            0,
            {
                "type": "text",
                "text": (
                    "FORTSETZUNG EINER PAGINIERTEN VISUAL-EXTRAKTION\n"
                    "Die folgenden Evidenzeinheiten wurden bereits vollständig erfasst. "
                    "Gib ausschließlich weitere, noch nicht enthaltene klinische Zeilen, "
                    "Graphen, Zeilen oder Beziehungen aus. Wiederhole keine vorhandene Einheit. "
                    "Wenn nichts Weiteres vorhanden ist, evidence_units=[].\n\n"
                    + json.dumps(existing_summary, ensure_ascii=False, indent=2)
                ),
            },
        )
    return messages


def build_visual_messages(
    bundle: VisualContextBundle,
    max_annotations: int,
) -> List[Dict[str, Any]]:
    placeholder = bundle.placeholder

    system_prompt = f'''
Du extrahierst hochpräzise klinische Annotationen aus einem Visual und
nur seinem unmittelbar zugehörigen Textkontext.

{LANGUAGE_AND_EVIDENCE_RULES}

{VISUAL_EXCLUSION_RULES}

{SNAPSHOT_RULES}

{GERMAN_RECOMMENDATION_RULES}

{CONTEXTUAL_SUMMARY_RULES}

{ACTION_COMPLETENESS_RULES}

{TIMING_AND_LOGIC_RULES}

KERNREGELN

- Eine Annotation = eine klinische Logikeinheit.
- Tabelle: Zeilen-/Spaltenheader, Zellwert, Einheit und Fußnote verknüpfen.
- Tabelle: unterschiedliche Zeilen niemals verschmelzen; row_path/row_header
  als context.subjects und die vollständige Zeilenbeziehung erhalten.
- Algorithmus: vollständigen Pfad bis zum Endpunkt verfolgen.
- Graph: Achse, Schwelle, Zone, Legende und sichtbare Beziehung bewahren.
- Checkliste/Formular: klinische Pflichtpunkte und Handlungen extrahieren.
- Jede Annotation muss direkt im zugeschnittenen Visual belegt sein.
- source_modality=image verwenden, wenn das Visual allein genügt;
  image+text_context nur, wenn unmittelbar zugehöriger Text die sichtbare
  Beziehung klärt. source_modality=text_context niemals ausgeben.
- Keine benachbarte eigenständige Textregel importieren.
- Eigenschaften ohne Handlungsanweisung als classification.
- Explizite Gabe/Fortführung/Anpassung als Handlung.
- "Keine Gabe notwendig" als no_action, nicht automatisch must_not.
- Dosis, Route, Dauer, Frequenz, Timing und Trigger einer Handlung vollständig
  erfassen; reine Wirk-/Eigenschaftsdauern nicht als Frequenz ausgeben.
- Keine administrativen oder doppelten Annotationen.

ANNOTATIONSSCHEMA
{ANNOTATION_SCHEMA_TARGET}
'''.strip()

    user_text = f'''
MAX ANNOTATIONS:
{max_annotations}

DOKUMENT:
{placeholder.document_id}

SEITE:
{placeholder.page}

VISUAL PATH:
{bundle.visual_path}

VISUELLER KONTEXT:
{visual_context_text(placeholder)}

AUFGABE:
1. Klinische Relevanz des zugeschnittenen Visuals prüfen.
2. Bei klinischer Relevanz Visual plus nur unmittelbar nötigen Kontext nutzen.
3. Nur Annotationen ausgeben, deren evidence_text direkt aus dem zugeschnittenen
   Visual stammt. Zugehöriger Text darf erklären, aber keine eigene Annotation erzeugen.
4. Bei nichtklinischem oder nicht sicher lesbarem Visual annotations=[].
5. MAX ANNOTATIONS respektieren und semantische Duplikate vermeiden.
6. Nur JSON zurückgeben.
'''.strip()

    content: List[Dict[str, Any]] = [
        {"type": "text", "text": user_text},
        {
            "type": "text",
            "text": "PRIMÄRE ZUGESCHNITTENE/VERGRÖSSERTE VISUELLE EVIDENZ:",
        },
        {
            "type": "image_url",
            "image_url": {"url": encode_image_data_url(bundle.visual_path)},
        },
    ]

    if bundle.page_snapshot_path:
        content.extend(
            [
                {
                    "type": "text",
                    "text": (
                        "SEKUNDÄRER FULL-PAGE-KONTEXT: nur unmittelbar zugehörige "
                        "Überschrift, Beschriftung, Legende und Fußnote verwenden. "
                        "Andere Seitenbereiche und administrative Elemente ignorieren."
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": encode_image_data_url(bundle.page_snapshot_path)
                    },
                },
            ]
        )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]
