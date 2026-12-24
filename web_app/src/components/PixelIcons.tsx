interface IconProps {
  size?: number;
  className?: string;
}

export function IconKeyboard({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="1" y="3" width="14" height="10" fill="none" stroke="currentColor" strokeWidth="2" />
      <rect x="3" y="6" width="2" height="2" />
      <rect x="6" y="6" width="2" height="2" />
      <rect x="9" y="6" width="2" height="2" />
      <rect x="12" y="6" width="1" height="2" />
      <rect x="4" y="9" width="8" height="2" />
    </svg>
  );
}

export function IconCamera({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="5" y="2" width="6" height="2" />
      <rect x="1" y="4" width="14" height="10" fill="none" stroke="currentColor" strokeWidth="2" />
      <rect x="6" y="7" width="4" height="4" />
    </svg>
  );
}

export function IconGear({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="6" y="1" width="4" height="2" />
      <rect x="6" y="13" width="4" height="2" />
      <rect x="1" y="6" width="2" height="4" />
      <rect x="13" y="6" width="2" height="4" />
      <rect x="3" y="3" width="10" height="10" />
      <rect x="6" y="6" width="4" height="4" fill="var(--surface)" />
    </svg>
  );
}

export function IconSpeaker({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="2" y="6" width="3" height="4" />
      <rect x="5" y="4" width="2" height="8" />
      <rect x="7" y="2" width="2" height="12" />
      <rect x="11" y="5" width="2" height="6" />
      <rect x="13" y="3" width="2" height="10" />
    </svg>
  );
}

export function IconStop({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="3" y="3" width="10" height="10" />
    </svg>
  );
}

export function IconCopy({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="2" y="2" width="8" height="2" />
      <rect x="2" y="2" width="2" height="8" />
      <rect x="5" y="5" width="9" height="9" fill="none" stroke="currentColor" strokeWidth="2" />
    </svg>
  );
}

export function IconClose({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="3" y="3" width="2" height="2" />
      <rect x="5" y="5" width="2" height="2" />
      <rect x="7" y="7" width="2" height="2" />
      <rect x="9" y="9" width="2" height="2" />
      <rect x="11" y="11" width="2" height="2" />
      <rect x="11" y="3" width="2" height="2" />
      <rect x="9" y="5" width="2" height="2" />
      <rect x="5" y="9" width="2" height="2" />
      <rect x="3" y="11" width="2" height="2" />
    </svg>
  );
}

export function IconUpload({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="7" y="2" width="2" height="8" />
      <rect x="5" y="4" width="2" height="2" />
      <rect x="9" y="4" width="2" height="2" />
      <rect x="2" y="12" width="12" height="2" />
      <rect x="2" y="9" width="2" height="3" />
      <rect x="12" y="9" width="2" height="3" />
    </svg>
  );
}

export function IconPaste({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="5" y="1" width="6" height="3" />
      <rect x="2" y="3" width="12" height="12" fill="none" stroke="currentColor" strokeWidth="2" />
      <rect x="5" y="7" width="6" height="2" />
      <rect x="5" y="10" width="4" height="2" />
    </svg>
  );
}

export function IconSend({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="2" y="7" width="10" height="2" />
      <rect x="8" y="4" width="2" height="2" />
      <rect x="10" y="6" width="2" height="4" />
      <rect x="8" y="10" width="2" height="2" />
    </svg>
  );
}

export function IconSun({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="7" y="1" width="2" height="2" />
      <rect x="7" y="13" width="2" height="2" />
      <rect x="1" y="7" width="2" height="2" />
      <rect x="13" y="7" width="2" height="2" />
      <rect x="3" y="3" width="2" height="2" />
      <rect x="11" y="3" width="2" height="2" />
      <rect x="3" y="11" width="2" height="2" />
      <rect x="11" y="11" width="2" height="2" />
      <rect x="5" y="5" width="6" height="6" />
    </svg>
  );
}

export function IconMoon({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="6" y="2" width="5" height="2" />
      <rect x="4" y="4" width="4" height="2" />
      <rect x="3" y="6" width="4" height="4" />
      <rect x="4" y="10" width="5" height="2" />
      <rect x="6" y="12" width="6" height="2" />
      <rect x="11" y="10" width="2" height="2" />
    </svg>
  );
}

export function IconMouth({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="2" y="5" width="2" height="2" />
      <rect x="4" y="4" width="3" height="2" />
      <rect x="7" y="5" width="2" height="1" />
      <rect x="9" y="4" width="3" height="2" />
      <rect x="12" y="5" width="2" height="2" />
      <rect x="1" y="7" width="14" height="2" />
      <rect x="2" y="9" width="2" height="2" />
      <rect x="12" y="9" width="2" height="2" />
      <rect x="4" y="11" width="8" height="2" />
      <rect x="4" y="8" width="8" height="1" fill="var(--surface)" />
    </svg>
  );
}

export function IconHistory({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="5" y="2" width="6" height="2" />
      <rect x="11" y="4" width="2" height="2" />
      <rect x="12" y="6" width="2" height="4" />
      <rect x="11" y="10" width="2" height="2" />
      <rect x="5" y="12" width="6" height="2" />
      <rect x="3" y="10" width="2" height="2" />
      <rect x="2" y="5" width="2" height="5" />
      <rect x="1" y="4" width="4" height="2" />
      <rect x="7" y="5" width="2" height="4" />
      <rect x="9" y="8" width="2" height="2" />
    </svg>
  );
}

export function IconDino({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" shapeRendering="crispEdges" className={className} aria-hidden="true">
      <rect x="8" y="2" width="6" height="4" />
      <rect x="10" y="3" width="1" height="1" fill="var(--surface)" />
      <rect x="9" y="6" width="3" height="1" />
      <rect x="6" y="6" width="4" height="5" />
      <rect x="10" y="8" width="2" height="1" />
      <rect x="4" y="8" width="2" height="3" />
      <rect x="2" y="7" width="2" height="2" />
      <rect x="6" y="11" width="2" height="3" />
      <rect x="9" y="11" width="2" height="2" />
      <rect x="10" y="13" width="2" height="1" />
    </svg>
  );
}
