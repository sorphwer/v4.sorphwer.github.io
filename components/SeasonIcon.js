import { FontAwesomeIcon } from '@fortawesome/react-fontawesome'
import { faFan, faLeaf, faSnowflake, faSun } from '@fortawesome/free-solid-svg-icons'

// The blog's date marker, one icon per quarter of the year:
// Jan–Mar fan, Apr–Jun sun, Jul–Sep leaf, Oct–Dec snowflake.
const SEASONS = [
  { icon: faFan, className: 'text-pink-300' },
  { icon: faSun, className: 'text-amber-300' },
  { icon: faLeaf, className: 'text-green-300' },
  { icon: faSnowflake, className: 'text-stone-300' },
]

export default function SeasonIcon({ date, className = '' }) {
  const season = SEASONS[Math.floor(new Date(date).getMonth() / 3)]
  return <FontAwesomeIcon icon={season.icon} className={`${season.className} ${className}`} />
}
