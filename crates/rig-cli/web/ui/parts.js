// The parts of the page that are in files of their own, in the order in which they are asked.
// Each exports a function that gets `page` and gives what it hooks into; ../README.md tells
// of both. To add one, write the file and name it here.

import { selection } from './selection.js'
import { sticky } from './sticky.js'
import { files } from './files.js'
import { sessionCommands } from './commands.js'
import { kin } from './kin.js'
import { line } from './line.js'
import { older } from './older.js'
import { work } from './work.js'
import { questions } from './questions.js'
import { profile } from './profile.js'
import { panels } from './panels.js'
import { create } from './create.js'
import { navigation } from './navigation.js'
import { terminal } from './terminal.js'
import { status } from './status.js'
import { presentation } from './presentation.js'

export const parts = [
  selection,
  sticky,
  files,
  panels,
  sessionCommands,
  kin,
  line,
  older,
  work,
  questions,
  profile,
  create,
  navigation,
  terminal,
  status,
  presentation,
]
